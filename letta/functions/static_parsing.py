"""
Describe a tool function from its source without running any of it.

Tool source is written by API callers, so it must never be executed in the server process.
Only the shapes below are understood: annotations built from builtin and typing types, and
Pydantic models declared in the same source as plain annotated fields.
"""

import ast
import inspect
import typing
from typing import Any, Callable, Dict, Literal

from pydantic import BaseModel, Field, create_model

from letta.functions.ast_parsers import _ALLOWED_TYPES

# generate_schema leaves these out, so their annotations never need resolving
_SKIPPED_PARAMETERS = {"self", "agent_state"}


def _resolve(node: ast.expr, names: Dict[str, Any]) -> Any:
    """Build a type from an annotation AST without evaluating it."""
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "typing" and node.attr in names:
        return names[node.attr]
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


def _field_definition(value: ast.expr | None) -> Any:
    """Translate the right hand side of a model field, keeping literal defaults and descriptions only."""
    if value is None:
        return ...
    if not (isinstance(value, ast.Call) and getattr(value.func, "id", getattr(value.func, "attr", None)) == "Field"):
        return ast.literal_eval(value)

    keywords = {keyword.arg: keyword.value for keyword in value.keywords}
    default_node = value.args[0] if value.args else keywords.get("default")
    if default_node is not None:
        default = ast.literal_eval(default_node)
    else:
        default = None if "default_factory" in keywords else ...
    description = ast.literal_eval(keywords["description"]) if "description" in keywords else None
    return Field(default, description=description)


def _build_model(node: ast.ClassDef, names: Dict[str, Any]) -> type[BaseModel]:
    fields = {}
    for statement in node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            fields[statement.target.id] = (_resolve(statement.annotation, names), _field_definition(statement.value))

    parent = next((names[b.id] for b in node.bases if isinstance(b, ast.Name) and b.id in names), BaseModel)
    return create_model(node.name, __base__=parent, __doc__=ast.get_docstring(node), **fields)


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
    names: Dict[str, Any] = {**_ALLOWED_TYPES, "Literal": Literal}
    function_node = None
    for node in ast.parse(source_code).body:
        if isinstance(node, ast.ClassDef) and _is_model(node, names):
            names[node.name] = _build_model(node, names)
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
