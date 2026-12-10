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


BOUNDED_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 10},
        "count": {"type": "integer", "minimum": 1, "maximum": 5},
        "code": {"type": "string", "pattern": r"^[A-Z]{3}$"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": [],
}


def test_min_length_violation_is_reported():
    with pytest.raises(SchemaValidationError, match="shorter than minLength"):
        validate(BOUNDED_SCHEMA, {"query": ""})


def test_max_length_violation_is_reported():
    with pytest.raises(SchemaValidationError, match="longer than maxLength"):
        validate(BOUNDED_SCHEMA, {"query": "way too long for this"})


def test_string_length_within_bounds_passes():
    validate(BOUNDED_SCHEMA, {"query": "ok"})


def test_minimum_violation_is_reported():
    with pytest.raises(SchemaValidationError, match="less than minimum"):
        validate(BOUNDED_SCHEMA, {"count": 0})


def test_maximum_violation_is_reported():
    with pytest.raises(SchemaValidationError, match="greater than maximum"):
        validate(BOUNDED_SCHEMA, {"count": 6})


def test_number_within_bounds_passes():
    validate(BOUNDED_SCHEMA, {"count": 3})


def test_pattern_violation_is_reported():
    with pytest.raises(SchemaValidationError, match="does not match pattern"):
        validate(BOUNDED_SCHEMA, {"code": "abc"})


def test_pattern_match_passes():
    validate(BOUNDED_SCHEMA, {"code": "ABC"})


def test_array_items_schema_validates_each_element():
    with pytest.raises(SchemaValidationError, match=r"'tags\[1\]': expected string, got int"):
        validate(BOUNDED_SCHEMA, {"tags": ["ok", 5]})


def test_array_items_schema_passes_when_all_elements_match():
    validate(BOUNDED_SCHEMA, {"tags": ["a", "b", "c"]})


def test_wrong_top_level_type_skips_length_and_range_checks_rather_than_crashing():
    # A non-string given where a string with minLength is expected shouldn't blow up computing
    # len() on it - the type-mismatch error alone should be reported.
    with pytest.raises(SchemaValidationError) as exc_info:
        validate(BOUNDED_SCHEMA, {"query": 123})
    errors = exc_info.value.errors
    assert any("expected string, got int" in e for e in errors)
    assert not any("minLength" in e for e in errors)
