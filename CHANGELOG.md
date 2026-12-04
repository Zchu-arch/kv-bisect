# Changelog

## 1.1.0rc1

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
