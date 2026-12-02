"""Zero-copy HuggingFace `DynamicCache` slicing on local PyTorch models (from the repository root: `python -m pip install ".[hf]"`)."""

from transformers import AutoModelForCausalLM, AutoTokenizer
from kv_bisect import HuggingFaceKVOracle, bisect

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id).eval()

chunks = [
    "Codename Zephyr launched in 2021.",
    "Unrelated weather report for Seattle.",
    "Zephyr's chief architect is Dr. Mei Lin.",
    "Unrelated cafeteria schedule.",
]

with HuggingFaceKVOracle(
    model=model,
    tokenizer=tokenizer,
    chunks=chunks,
    query="Question: Who is the chief architect of Codename Zephyr?\nAnswer:",
    max_new_tokens=8,
    mode="logprob_retention",
    epsilon_nats=0.50,
) as oracle:
    result = bisect(oracle=oracle, mode="bisection", standalone_seal=True)
    print("Model output:", oracle.baseline_answer)
    print(result.summary())
