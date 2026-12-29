import pytest

from letta.schemas.tool_rule import ChildToolRule, MaxCountPerStepToolRule, TerminalToolRule


@pytest.mark.parametrize(
    "template",
    [
        "{{ tool_name.__class__ }}",
        "{{ tool_name['__class__'] }}",
        "{{ cycler.__init__.__globals__ }}",
        "{{ range(10) }}",
        "{{ tool_name.upper() }}",
        "{{ 'a' * 1000000000 }}",
        "{{ tool_name|attr('__class__') }}",
        "{{ children|join(attribute='__class__') }}",
        "{{ children|join(', ', '__class__') }}",
        "{% for c in children %}{{ c }}{% endfor %}",
        "{% set x = 1 %}",
    ],
)
def test_unsafe_prompt_template_is_not_rendered(template):
    rule = ChildToolRule(tool_name="a", children=["b"], prompt_template=template)

    assert rule.render_prompt() is None


def test_documented_fields_are_substituted():
    child = ChildToolRule(tool_name="a", children=["b", "c"], prompt_template="{{ tool_name }} -> {{ children | join(', ') }}")
    max_count = MaxCountPerStepToolRule(tool_name="a", max_count_limit=2)

    assert child.render_prompt() == "a -> b, c"
    assert max_count.render_prompt() == "<tool_constraint>a: max 2 use(s) per turn</tool_constraint>"
    assert TerminalToolRule(tool_name="a").render_prompt() == "<tool_constraint>a ends the conversation when called</tool_constraint>"


def test_substituted_values_are_not_evaluated_again():
    rule = TerminalToolRule(tool_name="{{ range(10) }}")

    assert rule.render_prompt() == "<tool_constraint>{{ range(10) }} ends the conversation when called</tool_constraint>"
