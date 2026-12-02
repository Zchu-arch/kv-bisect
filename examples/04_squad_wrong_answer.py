"""Replay a public SQuAD wrong answer on CUDA with Qwen2.5-0.5B-Instruct."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kv_bisect import bisect, format_indexed_chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the original SQuAD dev-v1.1.json")
    parser.add_argument("--checkpoint", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()
    revision = "7ae557604adf67be50417f59c2c2f167def9a775"
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    article = next(a for a in dataset["data"] if a["title"] == "Super_Bowl_50")
    paragraphs = article["paragraphs"][15:19]
    chunks = [p["context"] for p in paragraphs]
    item = next(q for p in paragraphs for q in p["qas"] if q["id"] == "56beb7953aeaaa14008c92ab")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, revision=revision, torch_dtype=torch.float16, attn_implementation="eager"
    ).eval().to("cuda")

    @torch.inference_mode()
    def answer(context):
        messages = [
            {"role": "system", "content": "Use the supplied passages. Answer with a short exact answer only. If there is no supporting passage, answer UNKNOWN."},
            {"role": "user", "content": context + "\n\nQuestion: " + item["question"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=24,
                                   pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def matches(text):
        return text.lower().strip(" .!?") == "seattle seahawks"

    full = tuple(range(len(chunks)))
    initial = answer(format_indexed_chunks(chunks, full))
    print("Question:", item["question"])
    print("Gold:", item["answers"][0]["text"], "| Full-context answer:", initial)
    if not matches(initial):
        raise SystemExit("This configuration did not reproduce the recorded error.")
    result = bisect(chunks, check_fn=lambda ctx: matches(answer(ctx)))
    probes = {"full": full, "reduced": result.indices, "empty": ()}
    for i in result.indices:
        probes[f"without_doc_{i + 1}"] = tuple(j for j in result.indices if j != i)
    print("Retained document numbers:", result.one_based_docs)
    for label, seq in probes.items():
        answers = [answer(format_indexed_chunks(chunks, seq)) for _ in range(3)]
        print(label, answers)
        if any(matches(a) != (label in ("full", "reduced")) for a in answers):
            raise SystemExit("The independent replay diverged.")


if __name__ == "__main__":
    main()
