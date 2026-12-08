"""A minimal JSON Schema validator - just enough of the spec to validate a tool's arguments
against a declared schema, with no third-party dependency.

This project's tools declare their arguments as a JSON Schema `object` (the same shape OpenAI's
and Anthropic's tool-calling APIs use), so writing a small validator here - rather than reaching
for the full `jsonschema` package - keeps the "no framework, read it end to end" spirit of the
rest of this repo and means the validation logic doubles as documentation of exactly which subset
of the spec is actually supported.

Supported: `type` (object/string/number/integer/boolean/array), `properties`, `required`,
`enum`, and `additionalProperties: False`. Anything else in a schema (e.g. `minimum`, `pattern`,
nested object schemas) is simply not checked - this validates tool arguments, which in practice
are flat key/value maps of simple types, not arbitrary documents.
"""

from __future__ import annotations

from typing import Any

_TYPE_CHECKS: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class SchemaValidationError(ValueError):
    """Raised with every problem found, so a caller (or a model recovering from a bad call) sees
    everything wrong with one call rather than one error at a time."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def validate(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Validate `arguments` against an object-typed JSON Schema `schema`.

    Raises `SchemaValidationError` listing every problem found. Only validates schemas whose
    top-level `type` is "object" (or that omit `type`, treated as "object") - that's the only
    shape a tool's argument schema takes.
    """
    errors: list[str] = []
    properties: dict[str, Any] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])

    for name in required:
        if name not in arguments:
            errors.append(f"missing required argument: '{name}'")

    if schema.get("additionalProperties") is False:
        for name in arguments:
            if name not in properties:
                errors.append(f"unexpected argument: '{name}'")

    for name, value in arguments.items():
        prop_schema = properties.get(name)
        if prop_schema is None:
            continue
        errors.extend(_validate_value(name, value, prop_schema))

    if errors:
        raise SchemaValidationError(errors)


def _validate_value(name: str, value: Any, prop_schema: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected_type = prop_schema.get("type")
    if expected_type is not None:
        py_type = _TYPE_CHECKS.get(expected_type)
        if py_type is None:
            errors.append(f"'{name}': unsupported schema type '{expected_type}'")
        elif expected_type == "integer" and isinstance(value, bool):
            # bool is a subclass of int in Python; a JSON Schema "integer" should reject it.
            errors.append(f"'{name}': expected integer, got boolean")
        elif not isinstance(value, py_type):
            errors.append(f"'{name}': expected {expected_type}, got {type(value).__name__}")

    enum = prop_schema.get("enum")
    if enum is not None and value not in enum:
        errors.append(f"'{name}': {value!r} is not one of {enum}")

    return errors
