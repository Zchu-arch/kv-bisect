# kv-bisect

Debug RAG failures by finding a smaller set of retrieved passages that still reproduces the failure. Give `kv-bisect` the original passages and a repeatable pass/fail check. It returns the text and original document numbers so you can turn the result into a regression test.

**Which retrieved passages reproduce the wrong answer?** In a SQuAD example, Qwen answered “Seattle Seahawks” instead of “Pittsburgh Steelers.” Two of the four passages reproduced that wrong answer in all three reruns. Removing either passage changed the answer.

[Explore the case in your browser (English / 中文)](https://zchu-arch.github.io/kv-bisect/) · [Run the Python example](examples/04_squad_wrong_answer.py)

## Try it locally

With Git and Python 3.10 or newer, run:

```sh
git clone https://github.com/Zchu-arch/kv-bisect.git
cd kv-bisect
python -m pip install .
kv-bisect demo
```

The core has no runtime dependencies. The demo runs locally with a deterministic check, so you can try it without a model, GPU, or API key.

The first example has four documents: a charter naming **Linz**, a temporary notice naming **Graz**, a lunch menu, and a retraction of the notice. Removing the retraction alone changes the answer to Graz. Remove both the notice and its retraction, and the charter alone reproduces Linz.

| Check | Documents retained |
| --- | --- |
| Delete each document once from the full prompt | 1 and 4 |
| `kv-bisect` | 1 |

## How it works

In a public [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) example, Qwen2.5-0.5B-Instruct answered “Seattle Seahawks” when asked who lost to the Broncos in the divisional round. The gold answer is “Pittsburgh Steelers.” Of four supplied passages, documents 1 and 4 together reproduced the same wrong answer in three fresh generations. Removing either changed the answer. To replay on CUDA, install the `hf` extra, download the [SQuAD 1.1 development data](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) (Rajpurkar et al., CC BY-SA 4.0), then run `python examples/04_squad_wrong_answer.py dev-v1.1.json`. The [example](examples/04_squad_wrong_answer.py) pins the model revision.

The search tries removing passages from the right first and runs your check on each candidate. Keeping the left side unchanged can let a model server reuse a cached prompt prefix. A final deletion pass checks whether any individual passage can still be removed.

## Turn a failed request into a regression case

The 1.1 release candidate adds `capture` and `replay`. Start with the JSON request your application actually evaluated and point to the ordered array you want to shrink. For a RAG request this might be the passages that reached the model. For a validator it might be the batch of records it processed. Everything outside that array keeps its JSON value. Retained elements keep their order, types, and any IDs already present. Array positions in the reduced request shift as usual.

The [JSON equality example](examples/05_json_equality/) runs locally. From its directory:

```sh
kv-bisect capture request.json --at /data --out case.json -- python check.py
kv-bisect replay case.json --expect reproduced -- python check.py
kv-bisect replay case.json --expect healthy -- python check.py --fixed
```

Replay runs both the original batch and the reduced input through the updated validator. This catches changes that fix only the small example.

**Write a checker.** The command after `--` receives one JSON request on standard input and returns one word on standard output with process exit code 0. Write diagnostics to standard error. Each invocation starts a new process. For an expensive model, have the checker call your already-running service.

| Verdict | Meaning |
| --- | --- |
| `reproduced` | This specific failure occurred. |
| `healthy` | The application satisfied the expected behavior for this input. |
| `other` | A different or unexpected result occurred. |
| `invalid` | Deleting records made this input inapplicable to the check. |

Only `reproduced` keeps a candidate during search. Nonzero checker exits, timeouts and malformed output stop the command with exit code 2. For `replay`, exit 0 means **both** inputs met the expectation on every attempt. Exit 1 means a verdict differed. The JSON output reports observations separately for the original and reduced requests. Define what healthy means per input: after a RAG fix, the full request might need the correct answer while a reduced request missing the evidence should abstain.

**Capture and share.** The bundle holds the original request, the array's JSON Pointer, the retained zero-based positions, and check counts. It contains no checker command. Give a colleague the bundle and the trusted checker, application version and environment details needed to reproduce the run. A bundle contains the **full** request even when only two records remain; use shareable data or redact and recapture before sending it.

Use an empty pointer for a top-level array; `/a~1b` selects the key `a/b`. Group records that must travel together before capture, e.g. a tool call and its result. If IDs are positional in the application, make them explicit in records before capture. The tool preserves JSON values, not original wire bytes. Starting from logs requires identifying the records actually consumed.

Capture and replay each make two fresh checks per final input by default. Change `--repeat` for more observations, `--timeout` for the per-call limit, and `capture --max-calls` for the total call budget (default 256). Capture aborts if fresh final checks disagree with the search. Repeated agreement is observational evidence. Invalid subsets, nondeterminism and differences in the application environment limit what the reduced case can establish.

## Use your own check

```python
from kv_bisect import bisect

passages = [
    "Charter: Headquarters is in Linz.",
    "Interim notice: Headquarters is in Graz.",
    "Menu: Lunch starts at noon.",
    "Retraction: The interim notice is cancelled.",
]

def reproduces_linz(context):
    charter = "Headquarters is in Linz." in context
    notice = "Headquarters is in Graz." in context
    retracted = "interim notice is cancelled" in context
    return charter and (not notice or retracted)

result = bisect(passages, check_fn=reproduces_linz)
print(result.format_minimal_context())
```

```text
[Document 1]
Charter: Headquarters is in Linz.
```

For a real failure, replace `reproduces_linz` with a function that runs your pipeline on the supplied context and returns `True` when the behavior recurs. Keep the question and model settings fixed. The full input must pass your check. If the empty context also passes, the result contains zero passages.

For a deterministic check, the result is **1-minimal**: it passes, and removing any one retained passage makes it fail. Other passing sets can exist, including smaller ones. To look for alternatives, use `bisect(..., find_all=True, max_witnesses=4)` and inspect `result.all_witnesses`. Python indices start at zero; `result.one_based_docs` matches the document numbers printed in the context.

Enumeration stops at the witness budget. If removing material can turn a failing context into a passing one, the search can also miss alternative sets when it skips a failing branch.

## Run a saved case from the command line

Save the following as `case.json`:

```json
{
  "chunks": [
    "Project Aurora uses the Zurich lab.",
    "The office opens at nine.",
    "The Zurich lab's access code is R17."
  ]
}
```

```sh
kv-bisect run case.json --contains "Aurora && R17" --json-out result.json
```

This local text check keeps documents 1 and 3. The JSON report includes their original numbers, zero-based indices, and text. For an existing regression script, use `kv-bisect run case.json --cmd "python reproduce.py"`. The script reads the candidate file at the path in `KV_BISECT_CONTEXT_FILE` and exits with code 0 when it reproduces the behavior.

With `--find-all`, the terminal lists the document numbers of each set found. The JSON field `all_witnesses` contains the same sets as zero-based indices, matching Python’s `result.all_witnesses`. For example, `[[0], [2]]` means that document 1 alone and document 3 alone both pass the check.

## Test a model's answer

For a running OpenAI-compatible Chat Completions server, replace `YOUR_SERVED_MODEL` with the model ID configured on that server:

```sh
kv-bisect run case.json --model YOUR_SERVED_MODEL --base-url http://localhost:8000/v1 --query "What access code does Project Aurora need?" --contains "R17" --standalone-seal
```

With `--model`, the check looks for the substring in the **model's answer**. The client sends the selected passages and question to the configured endpoint. Set `OPENAI_API_KEY` to the credential intended for that endpoint. With `--standalone-seal`, the default API client issues additional verification requests. The Python result exposes the verification mode and call count as `standalone_mode` and `standalone_calls`.

For a local Hugging Face causal language model, run `python -m pip install ".[hf]"` from the repository root and see the [local model example](examples/03_huggingface_local_kv.py). It scores candidate contexts using a sliced KV cache when all layers retain the original prefix. For rolling or truncated caches it evaluates the full candidate. The offline compatibility tests use Qwen2 on CPU.

## Read the cache numbers

The demo's prefix-reuse numbers estimate how many passage tokens a cache could reuse under its accounting model. Actual cache hits depend on the server. The `API-reported cache` line and JSON fields `server_cached_tokens` and `server_prompt_tokens` cover the current search, including its verification requests. The one-time full-context request used to initialize the oracle is excluded. The counters stay at zero when the server omits usage.

## Examples and license

- [Python quickstart](examples/01_quickstart.py)
- [OpenAI-compatible endpoint example](examples/02_openai_vllm_prefix_cache.py)
- [Interactive walkthrough](docs/index.html) — open the file locally and step through either example in English or Chinese.

See the [release history](CHANGELOG.md) and [maintenance guide](CONTRIBUTING.md). Released under the [MIT License](LICENSE).
