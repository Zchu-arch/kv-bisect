# Maintaining kv-bisect

Report a bug with a small synthetic chunk list, the check you used, the expected and observed results, and the package and Python versions. For model backends, include the model family, backend version and verification mode. Replace private passages and credentials before posting.

## Test a change

From the repository root:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
kv-bisect demo
```

Installing the `hf` extra enables the offline Qwen2 test. It uses a randomly initialized model on CPU. The API tests use a local HTTP server.

## Release a version

Use a patch release for compatible fixes, a minor release for additive features and a major release for breaking changes to documented Python calls, CLI behavior or JSON fields. Keep the core runtime dependency-free. A bug fix should include a regression that fails on the previous release.

Update the version in `pyproject.toml`, `src/kv_bisect/__init__.py` and the API client's user agent. Add a changelog entry. Run the core and backend tests, build a wheel and install it in a clean environment. After CI passes on the release commit, tag that commit and publish the matching GitHub Release.
