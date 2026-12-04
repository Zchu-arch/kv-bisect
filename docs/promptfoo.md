# Reduce an existing Promptfoo failure

Use this when a test fails and one of its variables contains the retrieved passages. The reducer invokes the project's installed Promptfoo evaluator for each candidate. It tracks the original failed assertion even when another assertion fails on a different subset. A failed JSON result row can also identify unnamed cases.

## Run the offline example

From a source checkout, enter `examples/promptfoo`. Install the Python and Node packages once. The example provider uses a deterministic local policy lookup, so the evaluations need no API key.

```sh
python -m pip install "kv-bisect[promptfoo]"
npm install --save-dev promptfoo@0.127.0
npx promptfoo eval -c promptfooconfig.yaml --no-cache -o failed.json
kv-bisect promptfoo-reduce promptfooconfig.yaml --results failed.json --row 1 --var context --write-back
npx promptfoo eval -c promptfooconfig.yaml --no-cache
```

The original assertion requires “30 days”. Before the fix both tests fail. The reduced case contains only the archived 14-day policy. Enable the example fix with `export REFUND_FIX=1` in a POSIX shell or `$env:REFUND_FIX='1'` in PowerShell. Rerun the last command and both tests pass. [Example files](../examples/promptfoo/)

## Use your project

- Select a uniquely named test with `--test "description"`, or select a one-based row from a Promptfoo JSON export with `--results PATH --row N`. A saved row is checked against the current full evaluation before reduction. When several assertions fail, select the one-based component index with `--assertion N`.
- Select a text or array variable with `--var NAME`. Text is split on blank lines by default. Use `--separator " | "` for another literal delimiter. Arrays preserve their entries and order. String arrays require Promptfoo's `options.disableVarExpansion: true` so the original test consumes them as one input.
- The default `--search first` finds one smaller reproduction. `--search coverage` explores alternatives within budget. `--max-probes` defaults to 32 single-case evaluations, including fresh confirmations. A provider or model-based grader may make multiple service calls per evaluation. Use `--repeat N` for N fresh confirmations of each final input and `--timeout SECONDS` for the per-evaluation wait.
- Preview the result on standard output. Add `--write-back` to append the smaller test to the same file as the original. The reducer reruns the exact proposed test, including its new description, before writing. Repeating the same write is idempotent. A conflicting test name or an edited source file stops the write.
- Configs and external test lists may be JSON or YAML. External lists can be selected with `file://` paths or globs. JSON needs only the base Python package. YAML uses the `promptfoo` Python extra. Use a version of Node supported by your project-local Promptfoo; CI exercises Promptfoo 0.127.0 on Node 24.
- For multiple providers or prompts, select a one-based `--provider-index` or `--prompt-index` for the reduction. The saved case keeps its original matrix restrictions. A subsequent regular suite run exercises the project's usual matrix.

The adapter targets ordinary single-output evals with explicit test variables. Dynamic test generators, CSV suites, expanded variable matrices, executable configs, CLI-specific overrides and lifecycle extensions need a dedicated single-case config. The original and reduced tests execute the project's own providers and assertions, including any configured model graders. Reports distinguish an evaluated assertion mismatch from a provider error. A reduced case shows which input still triggers that assertion under the tested settings.
