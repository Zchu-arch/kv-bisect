"""kv-bisect: Prefix-cache-preserving `git bisect` for RAG passages, tool logs, and long LLM prompts."""

from .algorithms import (
    bisect,
    ddmin,
    enumerate_witnesses,
    fifo_jointcore,
    full_loo,
    iterative_loo,
    linear_prefix,
    polish_right_to_left,
    right_dfs_jointcore,
    seal_standalone,
)
from .hf import HuggingFaceKVOracle
from .oracle import (
    BaseOracle,
    FunctionOracle,
    OpenAICompatibleOracle,
    StepCallback,
    TruthTableOracle,
    longest_common_prefix,
    longest_contiguous_prefix,
)
from .types import (
    BisectResult,
    ProbeStep,
    SearchMode,
    StandaloneMode,
    TokenStats,
    format_indexed_chunks,
)

__version__ = "1.1.0rc1"

__all__ = [
    "__version__",
    "BisectResult",
    "ProbeStep",
    "SearchMode",
    "StandaloneMode",
    "StepCallback",
    "TokenStats",
    "format_indexed_chunks",
    "BaseOracle",
    "FunctionOracle",
    "TruthTableOracle",
    "OpenAICompatibleOracle",
    "HuggingFaceKVOracle",
    "bisect",
    "enumerate_witnesses",
    "polish_right_to_left",
    "seal_standalone",
    "full_loo",
    "iterative_loo",
    "linear_prefix",
    "ddmin",
    "fifo_jointcore",
    "right_dfs_jointcore",
    "longest_common_prefix",
    "longest_contiguous_prefix",
]
