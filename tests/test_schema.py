import pytest

from agent_toolkit.schema import SchemaValidationError, validate

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "count": {"type": "integer"},
        "mode": {"type": "string", "enum": ["fast", "slow"]},
    },
    "required": ["name", "count"],
    "additionalProperties": False,
}


def test_valid_arguments_pass():
    validate(SCHEMA, {"name": "x", "count": 3, "mode": "fast"})


def test_missing_required_argument_is_reported():
    with pytest.raises(SchemaValidationError, match="missing required argument: 'count'"):
        validate(SCHEMA, {"name": "x"})


def test_wrong_type_is_reported():
    with pytest.raises(SchemaValidationError, match="expected integer, got str"):
        validate(SCHEMA, {"name": "x", "count": "three"})


def test_boolean_is_rejected_for_integer_even_though_bool_is_an_int_subclass():
    with pytest.raises(SchemaValidationError, match="expected integer, got boolean"):
        validate(SCHEMA, {"name": "x", "count": True})


def test_enum_violation_is_reported():
    with pytest.raises(SchemaValidationError, match="is not one of"):
        validate(SCHEMA, {"name": "x", "count": 1, "mode": "medium"})


def test_additional_properties_false_rejects_unknown_keys():
    with pytest.raises(SchemaValidationError, match="unexpected argument: 'extra'"):
        validate(SCHEMA, {"name": "x", "count": 1, "extra": "nope"})


def test_multiple_problems_are_all_reported_together():
    with pytest.raises(SchemaValidationError) as exc_info:
        validate(SCHEMA, {"count": "oops", "extra": True})
    errors = exc_info.value.errors
    assert any("missing required argument: 'name'" in e for e in errors)
    assert any("expected integer, got str" in e for e in errors)
    assert any("unexpected argument: 'extra'" in e for e in errors)


def test_schema_without_additional_properties_restriction_allows_unknown_keys():
    open_schema = {"type": "object", "properties": {"x": {"type": "string"}}, "required": []}
    validate(open_schema, {"x": "ok", "y": "also fine"})
