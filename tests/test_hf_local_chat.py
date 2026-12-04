"""Check real decoder cache slices and independently replay localize's evidence."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kv_bisect import localize
from kv_bisect.cli import build_parser
from kv_bisect.local_chat import LocalChatOracle, generation_limit
from kv_bisect.local_cli import execute
from kv_bisect.rag import PassageRequest


REQUEST = {"model": "test", "temperature": 0, "max_tokens": 3,
           "messages": [{"role": "system", "content": "Keep A"},
                        {"role": "user", "content": "qABC?"}]}
SPANS = ["A", "B", "C"]


class LocalInputs(unittest.TestCase):
    def test_refuses_unhandled_options(self):
        for extra in ({"temperature": 1}, {"stop": ["END"]}, {"max_tokens": 0},
                      {"max_completion_tokens": 12}, {"tools": []}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                generation_limit({**REQUEST, **extra})

    def test_existing_input_cannot_be_overwritten(self):
        with TemporaryDirectory() as temp:
            filename = Path(temp) / "request.json"
            filename.write_text(json.dumps(REQUEST), encoding="utf-8")
            args = build_parser().parse_args(["localize", str(filename), "--out", str(filename)])
            with self.assertRaisesRegex(ValueError, "distinct"):
                execute(args)
            self.assertEqual(json.loads(filename.read_text(encoding="utf-8")), REQUEST)


class ChatTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        text = "|".join(m["role"] + ":" + m["content"] for m in messages) + "|assistant:"
        # Changing the first passage can also change the preceding token.
        text = text.replace("qA", "X")
        return [1] + [3 + ord(char) % 61 for char in text]

    def decode(self, ids, skip_special_tokens=True):
        return " " + ",".join(map(str, ids))


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires the hf extra")
class LocalDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, bos_token_id=1, eos_token_id=2,
                             pad_token_id=0, max_position_embeddings=256)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.model = Qwen2ForCausalLM(config).eval()
        cls.tokenizer = ChatTokenizer()
        cls.template = PassageRequest(REQUEST, SPANS)

    def oracle(self):
        return LocalChatOracle(self.model, self.tokenizer, self.template, wrong_answer=None,
                               epsilon_nats=None, reuse=True)

    def test_token_prefix_is_valid_after_a_boundary_merge_and_repeated_slices(self):
        oracle = self.oracle()
        self.assertIsNotNone(oracle.tape)
        for subset in ((1,), (0, 2), (1, 2), (), (0, 1)):
            prompt = oracle._prompt(subset)
            cached, score = oracle._score(prompt, cache=True)
            fresh, ref = oracle._score(prompt, cache=False)
            self.assertEqual(cached, fresh)
            self.assertAlmostEqual(score, ref, places=4)
        self.assertGreater(oracle.reused_tokens, 0)

    def test_expected_text_preserves_whitespace_and_replays_with_native_generate(self):
        oracle = self.oracle()
        with self.assertRaisesRegex(ValueError, "expected"):
            localize(self.model, self.tokenizer, REQUEST, passages=SPANS, answer=oracle.answer.lstrip())
        report = localize(self.model, self.tokenizer, REQUEST, passages=SPANS, answer=oracle.answer)
        for witness in report["witnesses"]:
            kept = tuple(i - 1 for i in witness["documents"])
            self.assertEqual(witness["request"], self.template.candidate(kept))
            self.assertEqual(oracle._text(oracle._generate(oracle._prompt(kept))), report["full"]["answer"])
            for row in witness["single_deletions"]:
                smaller = tuple(i for i in kept if i + 1 != row["removed_document"])
                answer = oracle._text(oracle._generate(oracle._prompt(smaller)))
                self.assertEqual(answer, row["answer"])
                self.assertNotEqual(answer, report["full"]["answer"])

    def test_native_generate_repairs_a_disagreeing_search_and_checks_alternatives(self):
        def generate(oracle, prompt, **kwargs):
            contains = lambda text: 3 + ord(text) % 61 in prompt
            accepted = contains("B") or contains("C")
            return [10 if accepted else 11]

        with patch.object(LocalChatOracle, "_generate", generate), patch.object(
                LocalChatOracle, "_run_probe", return_value=(False, -99.0)):
            report = localize(self.model, self.tokenizer, REQUEST, passages=SPANS, max_witnesses=2)
        self.assertFalse(report["empty"]["matches"])
        self.assertEqual({tuple(w["documents"]) for w in report["witnesses"]}, {(2,), (3,)})
        for witness in report["witnesses"]:
            self.assertTrue(witness["verification"]["matches"])
            self.assertFalse(witness["single_deletions"][0]["matches"])

    def test_score_and_empty_witness(self):
        report = localize(self.model, self.tokenizer, REQUEST, passages=SPANS, epsilon_nats=1000, reuse=False)
        self.assertEqual(report["criterion"], "total_logprob_retention")
        self.assertEqual(report["witnesses"][0]["documents"], [])
        self.assertGreaterEqual(report["empty"]["logprob"], report["full"]["logprob"] - 1000)
        self.assertEqual(report["search_prompt_tokens_reused"], 0)

    def test_alternative_hidden_in_a_failing_branch(self):
        req = {**REQUEST, "messages": [{"role": "user", "content": "ABCD?"}]}
        spans = list("ABCD")
        def generate(oracle, prompt, **kwargs):
            kept = "".join(ch for ch in spans if 3 + ord(ch) % 61 in prompt)
            return [10 if kept in {"AC", "AD", "ABCD"} else 11]
        with patch.object(LocalChatOracle, "_generate", generate), patch.object(
                LocalChatOracle, "_run_probe", return_value=(False, -99.0)):
            report = localize(self.model, self.tokenizer, req, passages=spans, max_witnesses=3)
        # The full set also passes single-deletion minimality in this nonmonotonic case.
        self.assertEqual({tuple(w["documents"]) for w in report["witnesses"]},
                         {(1, 3), (1, 4), (1, 2, 3, 4)})
