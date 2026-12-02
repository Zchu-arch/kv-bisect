"""Offline integration test for the optional Hugging Face backend."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest
import warnings

from kv_bisect import HuggingFaceKVOracle, bisect


class TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[3 + ord(char) % 60 for char in text])

    def decode(self, values, skip_special_tokens=True):
        return " ".join(map(str, values))


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires the hf extra")
class TestModelCache(unittest.TestCase):
    def test_sliding_cache_falls_back_to_full_evaluation(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from transformers import cache_utils

        if not hasattr(cache_utils, "DynamicSlidingWindowLayer"):
            self.skipTest("this Transformers version has no rolling DynamicCache layer")
        config = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, bos_token_id=1, eos_token_id=2,
            use_sliding_window=True, sliding_window=5, layer_types=["sliding_attention"] * 2,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = Qwen2ForCausalLM(config).eval()
        with HuggingFaceKVOracle(model, TinyTokenizer(), ["A", "B", "C"], "Q?", max_new_tokens=3) as oracle:
            for indices in ((0,), (0, 2)):
                self.assertEqual(oracle._effective_prefix_len(indices), 0)
                self.assertEqual(oracle._teacher_forced_pass(indices, use_cache_slice=True),
                                 oracle._teacher_forced_pass(indices, use_cache_slice=False))

    def test_prefix_slice_matches_full_forward(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        config = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(713)
            model = Qwen2ForCausalLM(config).eval()
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*past_key_values.*deprecated.*", category=FutureWarning)
            for mode in ("exact_greedy", "logprob_retention"):
                with self.subTest(mode=mode), HuggingFaceKVOracle(
                    model, TinyTokenizer(), ["A", "B", "C"], "Q?", mode=mode, max_new_tokens=3
                ) as oracle:
                    oracle.evaluate((1, 2))
                    before = oracle.stats.reused_prefix_tokens
                    oracle.evaluate((1,))
                    self.assertEqual(oracle.stats.reused_prefix_tokens, before)
                    for indices in ((0,), (0, 2), (1,), ()):
                        cached = oracle._teacher_forced_pass(indices, use_cache_slice=True)
                        full = oracle._teacher_forced_pass(indices, use_cache_slice=False)
                        self.assertEqual(cached[0], full[0])
                        self.assertAlmostEqual(cached[1], full[1], places=4)
                    result = bisect(oracle=oracle, standalone_seal=True)
                    self.assertTrue(oracle.verify_standalone(result.indices))
