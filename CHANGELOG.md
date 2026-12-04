# Changelog

## 1.5.0

- Find the passages behind an answer directly from a captured chat request and a local Hugging Face model with `kv-bisect localize`. The same operation is available in Python with an already-loaded model and tokenizer.
- Reuse the original prompt's KV prefix during search. Verify the reduced request and its single deletions with fresh generation and show their answers. Save the reduced request for downstream replay.
- Search for alternate passage sets, check a log-probability tolerance, and compare timings with prefix reuse disabled or with iterative single deletion.

## 1.4.0

- Reproduce the exact text of a wrong answer from a failed Promptfoo result with `--match output`. Written regressions retain the original assertions and add a literal check for the observed answer.
- Compare full, empty and reduced outputs in the JSON report. An already-minimal input completes successfully without adding a duplicate test. An inconclusive search returns its available observations and exits with status 2.
- In the default first-witness search, check one singleton after the empty input clears the failure. Recognize file-based test definitions and explain how to supply a replayable case.

## 1.3.0

- Reduce an existing Promptfoo test by its description or a failed row in an exported evaluation. Track the same assertion across passage deletions using the project's provider and grading code.
- Preview the reduced test or append it beside the original in a YAML or JSON suite. Confirm both with fresh evaluations before saving, and detect conflicting or duplicate writes.
- Include a runnable refund-policy example and a CI integration test that replays the original and reduced tests before and after the fix.

## 1.2.0

- Capture one verified reproduction with `rag-capture --search first` or investigate alternative reproductions with the existing coverage search.
- Replay logged Chat Completions requests that use streaming. A complete text answer requires a stop reason and the final SSE marker.
- Create, validate and run a suite of saved cases. Set an API-call ceiling before running and export JSON, JUnit XML and standalone HTML results.
- Run the same full and reduced requests in Promptfoo using a generated provider and assertions.

## 1.1.0

- Reproduce a wrong answer on an OpenAI-compatible Chat Completions service from the original request and a list of passage spans. Export the reduced request and a replay bundle.
- Check whether removing a passage from the full request changes the answer, and look for other passage sets that reproduce it. Keep observed outcomes and the search limits visible.
- Replay a captured RAG case against an updated service. Check the full and reduced requests against their expected answers, including cases where only the reduced input should lead to abstention.

- Capture a failing JSON request by shrinking one ordered array while preserving its surrounding fields. Reuse the existing search and save a portable, data-only case.
- Replay the original and reduced requests independently through a caller-supplied checker. Distinguish the target failure, healthy behavior, other outcomes, invalid inputs and checker faults.
- Limit checker calls and runtime and report repeated observations for each input. The existing `run --cmd` remains a binary text check. When combined with `--contains` it searches merged output, including stderr; use the structured checker when runner errors must abort.

## 1.0.1

- Verify the full input before searching when a custom oracle has no validated baseline.
- Preserve the model's sliding-window cache configuration and fall back to full evaluation when the original document prefix is unavailable.
- Reject missing model answers and blank substring targets. Keep request credentials scoped to the configured endpoint on redirects.
- Protect the input case from being overwritten by the CLI report.
- Label modeled token reuse as an estimate, and replay the recorded probes in the bilingual walkthrough.

## 1.0.0

First stable release. The Python package, CLI and JSON output support ordered context reduction, alternative witnesses, per-search API usage and optional independent verification.

- Reject malformed passage lists, empty text-search terms and invalid witness budgets.
- Count local Hugging Face prefix reuse using the document tape actually sliced during inference.
- Support the legacy and current Hugging Face model cache interfaces.
