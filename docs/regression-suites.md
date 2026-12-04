# Run RAG regressions in CI

A suite replays saved Chat Completions requests against a model endpoint. Each case checks the full input and a verified reduced input. Commit the manifest, its bundles and any revised prompts together. A bundle includes the original request and passages, so choose fixtures you can keep in that repository.

## Try the worked example

The wheel includes the [Tesla example](../examples/rag-chat/tesla/) with a case, a replacement system prompt and a two-case manifest. Create it in a new directory and check it offline.

```sh
kv-bisect suite example tesla-demo
cd tesla-demo
kv-bisect suite check suite.json --max-calls 8
```

With a server hosting the model specified by the fixture, run both cases and write reports. Set `OPENAI_API_KEY` if the endpoint requires authentication.

```sh
kv-bisect suite run suite.json --base-url http://localhost:8000/v1 --max-calls 8 --junit results.xml --html results.html --json-out results.json
```

The original prompt case expects `1879` on both requests. The revised prompt case expects `1874` on the full request and `UNKNOWN` on the reduced input. The default of two fresh calls per input makes eight requests in total.

## Add your own cases

Capture a failure using `rag-capture`. Choose `--search first` when you need one checked reproduction quickly, or `--search coverage` when you need to inspect other reproductions and the answers after individual deletions. Then initialize a suite from one or more saved bundles.

```sh
kv-bisect suite init regressions/suite.json regressions/billing.json regressions/search.json
```

The generated expectations reproduce the recorded wrong answers. Edit them to verify a change. This example tests a correct answer on the full request and abstention when evidence is missing.

```json
{
  "format": "kv-bisect/suite-v1",
  "cases": [
    {
      "name": "Returns / revised prompt",
      "bundle": "billing.json",
      "system_prompt_file": "revised.txt",
      "expect_answer": "30 days",
      "reduced_answer": "UNKNOWN"
    }
  ]
}
```

Use unique case names. Paths resolve under the manifest's directory. Omit `system_prompt_file` to keep the original prompt. Omit `reduced_answer` to use `expect_answer` for both inputs. To test another deployment, set `--base-url` or override every model ID with `--model`. Matching ignores case and outer whitespace. Each expected value must be a string, including years and numeric IDs.

## Pull-request checks

On a runner that can reach the endpoint, add the following steps after checkout and Python setup. Set the repository variable `RAG_BASE_URL` and, for an authenticated server, the secret `RAG_API_KEY`. Run private-endpoint checks only on trusted changes.

```yaml
- run: python -m pip install https://github.com/Zchu-arch/kv-bisect/releases/download/v1.2.0/kv_bisect-1.2.0-py3-none-any.whl
- run: kv-bisect suite run regressions/suite.json --base-url "$RAG_BASE_URL" --max-calls 32 --junit results.xml --html results.html
  shell: bash
  env:
    RAG_BASE_URL: ${{ vars.RAG_BASE_URL }}
    OPENAI_API_KEY: ${{ secrets.RAG_API_KEY }}
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: rag-results
    path: |
      results.xml
      results.html
```

An exit code of 0 means every case passed, 1 means at least one answer differed, and 2 means a configuration or execution error occurred. All cases are validated before the first model call. During execution, an endpoint error marks its case as an error and later cases still run. The HTML and JSON reports include observed answers; the JUnit report includes details for failures and errors.

## Use Promptfoo

Export a suite into a new directory. The export writes the requests, a Python provider and a Promptfoo config. Each case becomes two tests. Saved model parameters, system-prompt overrides, passage order and answer matching are preserved.

```sh
kv-bisect suite export-promptfoo regressions/suite.json --out promptfoo-regressions
cd promptfoo-regressions
export OPENAI_BASE_URL=http://localhost:8000/v1
promptfoo eval -c promptfooconfig.json --no-cache --repeat 2
```

Use the Python environment where `kv-bisect` is installed. Set `PROMPTFOO_PYTHON` to its executable if Promptfoo uses another interpreter. On PowerShell, set the endpoint with `$env:OPENAI_BASE_URL='http://localhost:8000/v1'`. The export contains the full requests. Endpoint addresses and authorization headers are supplied at runtime. [Promptfoo Python providers](https://www.promptfoo.dev/docs/providers/python/)
