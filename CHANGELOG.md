# Changelog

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
