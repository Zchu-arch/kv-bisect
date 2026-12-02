"""Run kv-bisect against vLLM (`--enable-prefix-caching`), SGLang, OpenAI, or DeepSeek.

Keeping fixed `[Document i]` headers on the left preserves byte-identical prompt prefixes across
probes for prefix-caching servers when prompts exceed the server's block threshold on a warm worker.
"""

import os
from kv_bisect import OpenAICompatibleOracle, bisect

chunks = [f"Routine compliance note #{i + 1}." for i in range(32)]
chunks[1] = "Clause 4.2: Project Nimbus is governed by Swiss law."
chunks[19] = "Addendum B: Disputes under Swiss law are arbitrated in Geneva."

if not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY (and optional OPENAI_BASE_URL for vLLM/SGLang/DeepSeek) to run live.")
else:
    oracle = OpenAICompatibleOracle(
        chunks,
        query="In which city are Project Nimbus disputes arbitrated?",
        model=os.environ.get("KV_BISECT_MODEL", "gpt-4o-mini"),
        expected_substring="Geneva",
    )
    result = bisect(oracle=oracle, mode="bisection")
    print(result.summary())
