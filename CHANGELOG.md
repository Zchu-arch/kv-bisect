# Changelog

## 1.0.0

First stable release. The Python package, CLI and JSON output support ordered context reduction, alternative witnesses, per-search API usage and optional independent verification.

- Reject malformed passage lists, empty text-search terms and invalid witness budgets.
- Count local Hugging Face prefix reuse using the document tape actually sliced during inference.
- Support the legacy and current Hugging Face model cache interfaces.
