import builtins

import pytest

from letta.functions.ast_parsers import coerce_dict_args_by_annotations, resolve_type


@pytest.mark.parametrize(
    "annotation",
    [
        "__import__('os')",
        "setattr(__builtins__, 'annotation_was_evaluated', True)",
        "int.__class__",
        "typing.List[int]",
        "[x for x in range(3)]",
        "lambda: 1",
        "list[__import__('os')]",
        "int if True else str",
        "print",
        "eval",
    ],
)
def test_unsafe_annotation_is_rejected_without_evaluation(annotation):
    with pytest.raises(ValueError, match="Unsupported annotation"):
        resolve_type(annotation)

    assert not hasattr(builtins, "annotation_was_evaluated")


@pytest.mark.parametrize(
    "annotation, value, expected",
    [
        ("Optional[str]", "hello", "hello"),
        ("Optional[int]", "3", 3),
        ("Optional[int]", None, None),
        ("int | None", "3", 3),
        ("Union[list[int], None]", "[1, 2]", [1, 2]),
        ("List[int]", "[1, 2]", [1, 2]),
        ("Dict[str, int]", '{"a": 1}', {"a": 1}),
        ("tuple[int, ...]", "[1, 2]", (1, 2)),
    ],
)
def test_allowed_annotations_still_coerce(annotation, value, expected):
    assert coerce_dict_args_by_annotations({"a": value}, {"a": annotation}) == {"a": expected}
