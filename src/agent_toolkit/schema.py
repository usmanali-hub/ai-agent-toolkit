"""A minimal JSON Schema validator - just enough of the spec to validate a tool's arguments
against a declared schema, with no third-party dependency.

This project's tools declare their arguments as a JSON Schema `object` (the same shape OpenAI's
and Anthropic's tool-calling APIs use), so writing a small validator here - rather than reaching
for the full `jsonschema` package - keeps the "no framework, read it end to end" spirit of the
rest of this repo and means the validation logic doubles as documentation of exactly which subset
of the spec is actually supported.

Supported: `type` (object/string/number/integer/boolean/array), `properties`, `required`,
`enum`, `additionalProperties: False`, `minLength`/`maxLength` (string), `minimum`/`maximum`
(number/integer), `pattern` (string, a regex), and `items` (array, a schema every element must
satisfy). Anything else in a schema (nested `object` property schemas, `uniqueItems`, etc.) is
simply not checked - this validates tool arguments, which in practice are flat key/value maps of
simple types and single-level arrays, not arbitrary documents.
"""

from __future__ import annotations

import re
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
    type_ok = True
    if expected_type is not None:
        py_type = _TYPE_CHECKS.get(expected_type)
        if py_type is None:
            errors.append(f"'{name}': unsupported schema type '{expected_type}'")
            type_ok = False
        elif expected_type == "integer" and isinstance(value, bool):
            # bool is a subclass of int in Python; a JSON Schema "integer" should reject it.
            errors.append(f"'{name}': expected integer, got boolean")
            type_ok = False
        elif not isinstance(value, py_type):
            errors.append(f"'{name}': expected {expected_type}, got {type(value).__name__}")
            type_ok = False

    enum = prop_schema.get("enum")
    if enum is not None and value not in enum:
        errors.append(f"'{name}': {value!r} is not one of {enum}")

    # The remaining checks only make sense once the value is known to be the right type - e.g.
    # `len(value)` on a non-string would itself raise, and a mistyped value already has an error.
    if not type_ok:
        return errors

    if isinstance(value, str):
        min_length = prop_schema.get("minLength")
        if min_length is not None and len(value) < min_length:
            errors.append(f"'{name}': length {len(value)} is shorter than minLength {min_length}")
        max_length = prop_schema.get("maxLength")
        if max_length is not None and len(value) > max_length:
            errors.append(f"'{name}': length {len(value)} is longer than maxLength {max_length}")
        pattern = prop_schema.get("pattern")
        if pattern is not None and re.search(pattern, value) is None:
            errors.append(f"'{name}': {value!r} does not match pattern {pattern!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = prop_schema.get("minimum")
        if minimum is not None and value < minimum:
            errors.append(f"'{name}': {value} is less than minimum {minimum}")
        maximum = prop_schema.get("maximum")
        if maximum is not None and value > maximum:
            errors.append(f"'{name}': {value} is greater than maximum {maximum}")

    if isinstance(value, list):
        items_schema = prop_schema.get("items")
        if items_schema is not None:
            for i, element in enumerate(value):
                errors.extend(_validate_value(f"{name}[{i}]", element, items_schema))

    return errors
