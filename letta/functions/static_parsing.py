"""
Describe a tool function from its source without running any of it.

Tool source is written by API callers, so it must never be executed in the server process.
Only the shapes below are understood: annotations built from builtin, typing and datetime types
(including import and type aliases), and Pydantic models declared in the same source.
"""

import ast
import datetime
import inspect
import typing
from typing import Any, Callable, ClassVar, Dict, Iterator, Literal

from pydantic import BaseModel, Field, create_model

from letta.functions.ast_parsers import _ALLOWED_TYPES

# generate_schema leaves these out, so their annotations never need resolving
_SKIPPED_PARAMETERS = {"self", "agent_state"}


class _Module(dict):
    """The names an imported module offers to annotations."""


# Imports are matched against these tables, nothing is actually imported
_MODULES = {
    "typing": _Module({**_ALLOWED_TYPES, "Literal": Literal, "ClassVar": ClassVar}),
    "pydantic": _Module({"BaseModel": BaseModel}),
    "datetime": _Module({name: getattr(datetime, name) for name in ("date", "datetime", "time", "timedelta")}),
}


def _resolve(node: ast.expr, names: Dict[str, Any]) -> Any:
    """Build a type from an annotation AST without evaluating it."""
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        module = names.get(node.value.id)
        if isinstance(module, _Module) and node.attr in module:
            return module[node.attr]
    if isinstance(node, ast.Constant):
        if node.value is None or node.value is Ellipsis:
            return node.value
        if isinstance(node.value, str):
            return _resolve(ast.parse(node.value, mode="eval").body, names)
    if isinstance(node, ast.Subscript):
        origin = _resolve(node.value, names)
        elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if origin is Literal:
            return Literal[tuple(ast.literal_eval(element) for element in elements)]
        args = tuple(_resolve(element, names) for element in elements)
        return origin[args if isinstance(node.slice, ast.Tuple) else args[0]]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return typing.Union[_resolve(node.left, names), _resolve(node.right, names)]
    raise ValueError(f"Unsupported annotation: {ast.unparse(node)}")


def _is_model(node: ast.ClassDef, names: Dict[str, Any]) -> bool:
    for base in node.bases:
        name = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", None)
        known = names.get(name)
        if name == "BaseModel" or (isinstance(known, type) and issubclass(known, BaseModel)):
            return True
    return False


def _literal(node: ast.expr, constants: Dict[str, Any]) -> Any:
    """Read a literal, a module level constant, or strings joined with +."""
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal(node.left, constants) + _literal(node.right, constants)
    return ast.literal_eval(node)


def _field_definition(value: ast.expr | None, constants: Dict[str, Any]) -> Any:
    """Translate the right hand side of a model field, keeping what shows up in the schema."""
    if value is None:
        return ...
    if not (isinstance(value, ast.Call) and getattr(value.func, "id", getattr(value.func, "attr", None)) == "Field"):
        return _literal(value, constants)

    keywords = {keyword.arg: keyword.value for keyword in value.keywords}
    default_node = value.args[0] if value.args else keywords.get("default")
    if default_node is not None:
        default = _literal(default_node, constants)
    else:
        default = None if "default_factory" in keywords else ...
    options = {key: _literal(keywords[key], constants) for key in ("alias", "description") if key in keywords}
    return Field(default, **options)


def _build_model(node: ast.ClassDef, names: Dict[str, Any], constants: Dict[str, Any]) -> type[BaseModel]:
    fields = {}
    for statement in node.body:
        if not (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)):
            continue
        annotation = statement.annotation
        if isinstance(annotation, ast.Subscript) and ast.unparse(annotation.value).endswith("ClassVar"):
            continue
        fields[statement.target.id] = (_resolve(annotation, names), _field_definition(statement.value, constants))

    bases = (names.get(base.id) for base in node.bases if isinstance(base, ast.Name))
    parent = next((base for base in bases if isinstance(base, type) and issubclass(base, BaseModel)), BaseModel)
    return create_model(node.name, __base__=parent, __doc__=ast.get_docstring(node), **fields)


def _statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Top level statements, including those guarded by if, try or with."""
    for node in body:
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            yield from _statements(node.body + getattr(node, "orelse", []) + getattr(node, "finalbody", []))
        else:
            yield node


def _record_import(node: ast.Import | ast.ImportFrom, names: Dict[str, Any]) -> None:
    for alias in node.names:
        if isinstance(node, ast.Import):
            if alias.name in _MODULES:
                names[alias.asname or alias.name] = _MODULES[alias.name]
        elif node.module in _MODULES and alias.name in _MODULES[node.module]:
            names[alias.asname or alias.name] = _MODULES[node.module][alias.name]


def _record_assignment(node: ast.Assign, names: Dict[str, Any], constants: Dict[str, Any]) -> None:
    """Remember constants and type aliases. Anything else is not something a schema can refer to."""
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
        return
    name = node.targets[0].id
    if isinstance(node.value, ast.Constant):
        constants[name] = node.value.value
        return
    try:
        names[name] = _resolve(node.value, names)
    except (ValueError, TypeError, KeyError, SyntaxError):
        pass  # an ordinary module level value


def _build_signature(node: ast.FunctionDef | ast.AsyncFunctionDef, names: Dict[str, Any]) -> inspect.Signature:
    args = node.args
    positional = args.posonlyargs + args.args
    first_default = len(positional) - len(args.defaults)

    described = [(arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, i >= first_default) for i, arg in enumerate(positional)]
    if args.vararg:
        described.append((args.vararg, inspect.Parameter.VAR_POSITIONAL, False))
    described += [(arg, inspect.Parameter.KEYWORD_ONLY, default is not None) for arg, default in zip(args.kwonlyargs, args.kw_defaults)]
    if args.kwarg:
        described.append((args.kwarg, inspect.Parameter.VAR_KEYWORD, False))

    parameters = []
    for arg, kind, has_default in described:
        annotation = inspect.Parameter.empty
        if arg.annotation is not None and arg.arg not in _SKIPPED_PARAMETERS:
            annotation = _resolve(arg.annotation, names)
        # The schema only needs to know whether a default exists, never its value
        default = None if has_default else inspect.Parameter.empty
        parameters.append(inspect.Parameter(arg.arg, kind, annotation=annotation, default=default))

    # A signature built from source may put a required parameter after an optional one
    return inspect.Signature(parameters, __validate_parameters__=False)


def build_function_stub(source_code: str) -> Callable:
    """
    Return an empty function with the name, docstring and signature of the last function in the source.

    Raises:
        ValueError: If there is no function, or it uses something that cannot be read statically.
    """
    names: Dict[str, Any] = {**_ALLOWED_TYPES, "Literal": Literal, "typing": _MODULES["typing"]}
    constants: Dict[str, Any] = {}
    function_node = None
    for node in _statements(ast.parse(source_code).body):
        if isinstance(node, ast.ClassDef) and _is_model(node, names):
            names[node.name] = _build_model(node, names, constants)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            _record_import(node, names)
        elif isinstance(node, ast.Assign):
            _record_assignment(node, names, constants)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function_node = node

    if function_node is None:
        raise ValueError("No function found in source code")

    def stub():
        pass

    stub.__name__ = function_node.name
    stub.__doc__ = ast.get_docstring(function_node, clean=False)
    stub.__signature__ = _build_signature(function_node, names)
    return stub
