"""CLI for verified RAG attribution on a local Hugging Face model."""
from __future__ import annotations

from importlib.util import find_spec
from importlib import resources
from pathlib import Path
import sys
import time

from .local_chat import generation_limit, localize
from .rag import PassageRequest
from .rag_cli import _distinct_paths
from .replay import _load, _write_bundle


def add_parser(sub):
    p = sub.add_parser("localize", help="Find and independently verify the passages reproducing a local model answer.")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("input", nargs="?", type=Path, help="Captured text Chat Completions request JSON.")
    inputs.add_argument("--example", action="store_true", help="Run the bundled four-passage SQuAD request.")
    p.add_argument("--passages", type=Path, help="Ordered JSON list of exact passage spans (auto-detect [Document N] blocks).")
    p.add_argument("--message-index", type=int, help="Zero-based message containing the passages.")
    p.add_argument("--checkpoint", help="Local weights directory or Hugging Face model ID (default: request.model).")
    p.add_argument("--revision", help="Hugging Face checkpoint and tokenizer revision.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    p.add_argument("--attention", choices=("eager", "sdpa"), help="Match the deployment's attention implementation.")
    p.add_argument("--answer", "--wrong-answer", help="Require this exact full answer before running the search.")
    p.add_argument("--epsilon-nats", type=float, help="Use total target log-probability retention instead of exact text.")
    p.add_argument("--mode", choices=("bisection", "fwd_exp", "dnc", "galloping"), default="bisection")
    p.add_argument("--max-witnesses", type=int, default=1, help="Look for up to this many distinct verified sets.")
    p.add_argument("--no-prefix-cache", action="store_true", help="Disable KV reuse between search probes.")
    p.add_argument("--compare", nargs="+", choices=("recompute", "linear", "failmin"),
                   help="Time additional searches with the same model, request and verification.")
    p.add_argument("--out", type=Path, help="Save the JSON report including verified reduced requests.")
    p.add_argument("--reduced-out", type=Path, help="Save the first reduced Chat Completions request directly.")


def execute(args):
    import math
    input_file = args.input
    if args.example:
        input_file = resources.files("kv_bisect").joinpath("_rag_example", "request.json")
        if not input_file.is_file():
            input_file = Path(__file__).resolve().parents[2] / "examples/rag-chat/request.json"
    protected_paths = [p for p in (input_file, args.passages) if isinstance(p, Path)]
    _distinct_paths(protected_paths, [args.out, args.reduced_out])
    request = _load(input_file)
    passages = _load(args.passages) if args.passages else None
    PassageRequest(request, passages, args.message_index)
    generation_limit(request)
    if args.max_witnesses < 1 or (args.compare and args.max_witnesses != 1):
        raise ValueError("Choose a positive witness limit; comparisons measure one verified witness per method.")
    if args.epsilon_nats is not None and (not math.isfinite(args.epsilon_nats) or args.epsilon_nats < 0):
        raise ValueError("Supply a finite nonnegative --epsilon-nats.")
    comparisons = list(dict.fromkeys(args.compare or []))
    if "failmin" in comparisons and find_spec("failmin") is None:
        raise ValueError('Install the optional comparator with python -m pip install "failmin==0.2.0".')
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ValueError('Install the local model backend with python -m pip install "kv-bisect[hf]".') from exc
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose --device cpu or install a CUDA build of PyTorch.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable on this installation.")
    dtype = args.dtype if args.dtype != "auto" else ("float32" if device == "cpu" else "float16")
    checkpoint = args.checkpoint or request["model"]
    print(f"Loading {checkpoint} on {device} ({dtype}) ...", file=sys.stderr, flush=True)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=args.revision)
    config = {"attn_implementation": args.attention} if args.attention else {}
    major, minor = (int(n) for n in transformers.__version__.split(".")[:2])
    dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    config[dtype_arg] = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, revision=args.revision, **config).eval().to(device)
    load_time = time.perf_counter() - start
    settings = dict(mode=args.mode, epsilon_nats=args.epsilon_nats, answer=args.answer,
                    passages=passages, message_index=args.message_index)
    print("Replaying the original request and checking passage subsets ...", file=sys.stderr, flush=True)
    result = localize(model, tokenizer, request, reuse=not args.no_prefix_cache, max_witnesses=args.max_witnesses,
                      **settings)
    settings["answer"] = result["full"]["answer"]
    peers = {}
    for label in comparisons:
        method = "right-first" if label == "recompute" else label
        print(f"Running comparison: {label} ...", file=sys.stderr, flush=True)
        peers[label] = localize(model, tokenizer, request, method=method,
                                reuse=label != "recompute" and not args.no_prefix_cache, **settings)
    report = {"format": "kv-bisect/local-chat-v1", "model": request["model"], "checkpoint": checkpoint,
              "revision": getattr(model.config, "_commit_hash", None) or args.revision, "device": device,
              "dtype": dtype, "attention": getattr(model.config, "_attn_implementation", args.attention),
              "torch": str(torch.__version__), "transformers": transformers.__version__,
              "load_seconds": load_time, "result": result, "comparisons": peers}
    if args.out:
        _write_bundle(args.out, report)
    if args.reduced_out:
        _write_bundle(args.reduced_out, result["witnesses"][0]["request"])
    print(f"Full answer: {result['full']['answer']!r}")
    print(f"Criterion: {result['criterion']} | {result['passages']} passages | {result['prompt_tokens']} prompt tokens")
    if result["criterion"] == "exact_text":
        print(f"Without passages: {result['empty']['answer']!r}")
    for witness in result["witnesses"]:
        docs = ", ".join(map(str, witness["documents"])) or "(empty context)"
        print(f"Verified documents: {docs} | all {len(witness['single_deletions'])} single deletions clear the criterion")
        for deletion in witness["single_deletions"]:
            observed = repr(deletion["answer"]) if "answer" in deletion else f"logprob {deletion['logprob']:.3f}"
            print(f"  Without passage {deletion['removed_document']}: {observed}")
    if args.max_witnesses > 1:
        print(f"Found {len(result['witnesses'])} distinct sets (requested up to {args.max_witnesses}).")
    for label, row in [("right-first", result), *peers.items()]:
        print(f"{label}: {row['total_seconds']:.3f}s including setup and verification | "
              f"{row['search_prompt_tokens_reused']} prompt tokens reused across probes")
    if args.out:
        print(f"Report: {args.out}")
    if args.reduced_out:
        print(f"Reduced request: {args.reduced_out}")
    return 0
