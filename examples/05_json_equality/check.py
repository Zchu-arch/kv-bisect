"""Check one JSON Schema regression using a demo or an installed validator."""

import argparse
import json
import sys
from pathlib import Path


def json_key(value):
    """Use JSON types for equality, including numeric equality of 1 and 1.0."""
    if isinstance(value, dict):
        return ("object", frozenset((k, json_key(v)) for k, v in value.items()))
    if isinstance(value, list):
        return ("array", tuple(json_key(v) for v in value))
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    return (type(value).__name__, value)


def installed_validator(package_dir):
    package_dir = package_dir.resolve()
    if not (package_dir / "fastjsonschema" / "__init__.py").is_file():
        raise ValueError(f"No fastjsonschema installation in {package_dir}")
    sys.path.insert(0, str(package_dir))
    import fastjsonschema

    def accepts(schema, data):
        validate = fastjsonschema.compile(schema)
        try:
            validate(data)
        except fastjsonschema.JsonSchemaValueException as exc:
            return False if exc.rule == "uniqueItems" else None
        return True

    return accepts


def classify(request, accepts):
    if not isinstance(request, dict) or not isinstance(request.get("data"), list):
        return "other"
    schema = {"$schema": "http://json-schema.org/draft-07/schema", "type": "array", "uniqueItems": True}
    if request.get("schema") != schema:
        return "other"
    data = request["data"]
    accepted = accepts(request["schema"], data)
    if accepted is None:
        return "other"
    # Define the failure from the JSON equality rule, without giving the
    # reducer the values or positions of the upstream trigger.
    should_accept = len(set(map(json_key, data))) == len(data)
    if accepted == should_accept:
        return "healthy"
    return "reproduced" if should_accept else "other"


def demo_validator(fixed):
    def accepts(schema, data):
        # Model the historical collision for these top-level fixture elements.
        values = data if fixed else [str(v) if isinstance(v, bool) else v for v in data]
        return len(set(map(json_key, values))) == len(values)

    return accepts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed", action="store_true", help="Use the fixed demo validator")
    mode.add_argument("--package-dir", type=Path, help="Use fastjsonschema installed in this directory")
    args = parser.parse_args()
    accepts = installed_validator(args.package_dir) if args.package_dir else demo_validator(args.fixed)
    print(classify(json.load(sys.stdin), accepts))
