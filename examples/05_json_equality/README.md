# Reduce a real JSON validation regression

The JSON array `[true, "True"]` has two distinct values. Under a `uniqueItems` schema, fastjsonschema 2.22.2 rejected this array and 2.22.3 accepted it. The pair is an [upstream regression case](https://github.com/horejsek/python-fastjsonschema/commit/9bcc7638b927a007dcdb422f2b33edbca6e7c16b). Here we added four unrelated values around the pair to give the reducer a larger starting request. Every ordered subset of this fixture should pass the schema.

### Try it offline

From this directory, with `kv-bisect` installed, use the small standard-library checker that models this specific collision:

```sh
kv-bisect capture request.json --at /data --out case.json -- python check.py
kv-bisect replay case.json --expect healthy -- python check.py --fixed
```

Capture keeps the original elements at zero-based indices 2 and 4, preserving their boolean and string types. Replay checks both the six-element request and the two-element request. The schema stays in place.

### Test the actual releases

Install the two validators into separate local directories. Both checker commands use your current Python interpreter.

```sh
python -m pip install --no-deps --target .fast-old fastjsonschema==2.22.2
python -m pip install --no-deps --target .fast-new fastjsonschema==2.22.3
kv-bisect capture request.json --at /data --out upstream-case.json -- python check.py --package-dir .fast-old
kv-bisect replay upstream-case.json --expect reproduced -- python check.py --package-dir .fast-old
kv-bisect replay upstream-case.json --expect healthy -- python check.py --package-dir .fast-new
```

The checker compares the selected package with a type-aware JSON equality check. A false `uniqueItems` rejection counts as `reproduced`. Agreement counts as `healthy`. A different disagreement or an out-of-scope schema gives `other`. The checker receives no expected trigger positions or values. A checker crash exits with an error.
