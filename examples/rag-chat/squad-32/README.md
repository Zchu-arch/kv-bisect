# Reproducing a Qwen answer across 32 SQuAD passages

The question is “Who lost to the Broncos in the divisional round?” The source names the Pittsburgh Steelers. Given 32 passages, Qwen answered “The Panthers lost to the Denver Broncos in the divisional round of the 2015 NFL season.” Each search below had to reproduce that entire sentence. Verification generated the answer with the retained passages, then dropped each one in turn and checked that the answer changed.

| Search, in run order | Prompt tokens computed during search | Time including verification | Passages retained |
| --- | ---: | ---: | ---: |
| Right-first with KV reuse | 229,940 | 59.6 s | 18 |
| Right-first with full recomputation | 498,819 | 75.2 s | 18 |
| Iterative single deletion with KV reuse | 373,856 | 70.1 s | 19 |
| FailMin 0.2.0 with KV reuse | 136,759 | 55.7 s | 20 |

The model received 4,613 prompt tokens in the original request. The token column sums the prompt tokens freshly processed over search probes. Elapsed times include the original answer, search and independent verification, with weights already loaded. All four methods used the same model and final checks. FailMin called the same scoring and KV reuse implementation through an adapter. It finished fastest in this run.

Turning on KV reuse cut search prefill by 53.9% for the right-first strategy. The two runs found different 18-passage sets. Small numerical differences can change the search path, and multiple sets can pass the final checks.

We repeated the pair in a fresh process with weights loaded once, calling `localize(..., reuse=False)` first and `localize(..., reuse=True)` second. Full recomputation took **53.6 s**, and prefix reuse took **46.6 s**. Each configuration produced the same token counts and retained positions as in its first run. In the four-passage version of the question, one run took 8.2 s with reuse and 7.3 s with full recomputation. [Four-passage input](../request.json) · [Measured outputs, retained positions and deletion checks](results.json)

## Run the comparison

Use a CUDA-enabled PyTorch installation and run the commands below from this directory. These measurements used one NVIDIA GeForce RTX 4060 Laptop GPU, float16, SDPA, PyTorch 2.14.1+cu126 and Transformers 4.44.0.

```sh
python -m pip install "kv-bisect[hf]==1.5.0" "transformers==4.44.0" "failmin==0.2.0"
kv-bisect localize request.json --revision 7ae557604adf67be50417f59c2c2f167def9a775 --device cuda --dtype float16 --attention sdpa --compare recompute linear failmin --out report.json
```

The request uses paragraphs 0–31 of the `Super_Bowl_50` article from the SQuAD v1.1 development set and question `56beb7953aeaaa14008c92ab`. The paragraphs are in source order with numbered passage headers. The question and system instruction use the same format as the bundled four-passage example. Passage text and question by Rajpurkar et al., distributed here under CC BY-SA 4.0. [SQuAD data](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
