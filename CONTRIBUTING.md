# Maintaining kv-bisect

For a chat request, report the model identifier, backend version, expected answer, observed answer and `kv-bisect` version. A small public request and passage list are enough to start. For a custom checker, include the ordered records it reads and the verdict it returned. A replay bundle contains the original input: redact private passages and credentials and verify the sanitized case before posting.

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

Update the version in `pyproject.toml`, `src/kv_bisect/__init__.py`, the API client's user agent and the versioned documentation links. Add a changelog entry. Run the core and backend tests, build both distributions and install the wheel in a clean environment. After CI passes on the release commit, tag that commit and attach the wheel and source distribution to the matching GitHub Release.

The manual **Publish a GitHub release to PyPI** workflow can distribute those same files using PyPI trusted publishing. Configure the pending publisher on PyPI with repository `Zchu-arch/kv-bisect`, workflow `publish-pypi.yml`, and environment `pypi`. Run the workflow from `main` with the published tag. [PyPI trusted publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
