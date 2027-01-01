"""将 TinyMooncake 仓库根目录加入 PYTHONPATH 后运行双卡集成测试。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from threading import Event
from unittest.mock import patch

import torch

from generate import Scheduler, generate_batch
from test_generate import CountingModel, NumberTokenizer


@unittest.skipUnless(
    torch.cuda.device_count() >= 2 and find_spec("tinymooncake"), "需要两张 CUDA 卡和 TinyMooncake"
)
class AsyncTests(unittest.TestCase):
    def setUp(self):
        from tinymooncake import TransferEngine

        self.engine = TransferEngine()
        self.p = CountingModel("cuda:0")
        self.d = CountingModel("cuda:1")
        self.s = Scheduler(
            self.p,
            NumberTokenizer(),
            decode_model=self.d,
            transfer_engine=self.engine,
            block_size=2,
            num_blocks=16,
            prefill_chunk_size=32,
        )

    def test_batch_submitted_before_unrelated_decode_finishes(self):
        s = self.s
        a = s.add_request("1 2 3", 3)
        self.assertEqual(s.step(), {})
        b = s.add_request("1 2 4", 2)
        c = s.add_request("2 1", 2)
        submitted = Event()
        copy = self.engine.transfer_async

        def submit(src, dst, batch, **options):
            self.assertEqual(len(batch), 2)
            self.assertIn(s.pool.block_table(a)[0], options["exclude_blocks"])
            handle = copy(src, dst, batch, **options)
            submitted.set()
            return handle

        def require_submission(_model, _args):
            self.assertTrue(submitted.wait(timeout=10))

        with (
            patch.object(self.engine, "transfer_async", side_effect=submit) as send,
            self.d.register_forward_pre_hook(require_submission),
        ):
            self.assertEqual(s.step(), {})
            send.assert_called_once()
        self.assertEqual(s.step(), {a: "4 5 6", b: "5 6", c: "2 3"})
        self.assertEqual(self.d.histories[-1], [[1, 2, 3, 4, 5], [1, 2, 4, 5], [2, 1, 2]])
        self.assertEqual(s.handoff_requests, 3)
        self.assertEqual(s.pool.num_free_blocks, 16)

    def test_wait_failure_rolls_back_and_retries(self):
        s = self.s
        rid = s.add_request("1 2 3", 3)
        copy = self.engine.transfer_async

        def submit(*args, **kwargs):
            handle = copy(*args, **kwargs)
            wait = handle.wait

            def fail():
                wait()
                self.assertTrue(s.pool.block_table(rid))
                raise RuntimeError("handoff failed")

            handle.wait = fail
            return handle

        with (
            patch.object(self.engine, "transfer_async", side_effect=submit),
            self.assertRaisesRegex(RuntimeError, "handoff failed"),
        ):
            s.step()
        self.assertEqual(s.pool.block_table(rid), ())
        self.assertEqual((s.handoff_requests, s.prefill_tokens), (0, 0))
        self.assertEqual(list(s.stream())[-1].text, "4 5 6")
        self.assertEqual(s.pool.num_free_blocks, 16)

    def test_bidirectional_handoff_in_one_step(self):
        s = self.s
        conversation = s.add_turn("chat", "3", 2)
        self.assertEqual(s.step(), {})
        other = s.add_request("5 6", 2)
        with patch.object(self.engine, "transfer_async", wraps=self.engine.transfer_async) as send:
            self.assertEqual(s.step(), {conversation: "2 3"})
            self.assertCountEqual([call.args[0].device.index for call in send.call_args_list], [0, 1])
        self.assertEqual(s.step(), {other: "7 8"})
        s.add_turn("chat", "7", 2)
        self.assertEqual(list(s.stream())[-1].text, "2 3")
        self.assertEqual(s.skipped_prompt_tokens, 4)
        self.assertEqual(self.p.histories[-1], [[0, 3, 1, 2, 3, 0, 7, 1]])

    def test_other_phase_failure_drains_submitted_batch(self):
        s = self.s
        a = s.add_request("1", 3)
        self.assertEqual(s.step(), {})
        b = s.add_request("4 5", 2)
        submitted = Event()
        drained = Event()
        copy = self.engine.transfer_async

        def submit(*args, **kwargs):
            handle = copy(*args, **kwargs)
            wait = handle.wait

            def drain():
                wait()
                self.assertTrue(s.pool.block_table(b))
                drained.set()

            handle.wait = drain
            submitted.set()
            return handle

        def fail_decode(_model, _args):
            self.assertTrue(submitted.wait(timeout=10))
            raise RuntimeError("decode failed")

        with (
            patch.object(self.engine, "transfer_async", side_effect=submit),
            self.d.register_forward_pre_hook(fail_decode),
            self.assertRaisesRegex(RuntimeError, "decode failed"),
        ):
            s.step()
        self.assertTrue(drained.is_set())
        self.assertEqual(s.pool.block_table(b), ())
        self.assertEqual(s.step(), {})
        self.assertEqual(s.step(), {a: "2 3 4", b: "6 7"})

    def test_reverse_handoff_and_prefix_reuse(self):
        s = self.s
        with patch.object(self.engine, "transfer_async", wraps=self.engine.transfer_async) as send:
            s.add_turn("chat", "3", 4)
            self.assertEqual(list(s.stream())[-1].text, "2 3 4 5")
            self.assertEqual([call.args[0].device.index for call in send.call_args_list], [0, 1])
        s.add_turn("chat", "7", 2)
        self.assertEqual(list(s.stream())[-1].text, "2 3")
        self.assertEqual(s.skipped_prompt_tokens, 6)
        self.assertEqual(self.p.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1]])

    def test_no_handoff_on_eos_cancel_or_incomplete_prompt(self):
        s = self.s
        s.prefill_chunk_size = 2
        with patch.object(self.engine, "transfer_async", wraps=self.engine.transfer_async) as send:
            rid = s.add_request("1 2 3", 5)
            self.assertEqual(s.step(), {})
            self.assertTrue(s.cancel_request(rid))
            self.assertEqual(s.step(), {rid: ""})
            self.assertEqual(s.generate_batch(["8"], 2), [""])
            self.assertEqual(s.generate_batch(["4"], 1), ["5"])
            send.assert_not_called()

    @torch.inference_mode()
    def test_chunked_qwen_matches_synchronous_backend(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(11)
        config = Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            eos_token_id=None,
            pad_token_id=0,
        )
        p = Qwen2ForCausalLM(config).eval().to("cuda:0")
        d = deepcopy(p).to("cuda:1")
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        prompts = ["1 2 3", "1 2 4 5 6", "7 8 9"]
        options = {"block_size": 2, "num_blocks": 16, "prefill_chunk_size": 3, "decode_model": d}
        expected = generate_batch(p, tokenizer, prompts, 4, **options)
        actual = generate_batch(p, tokenizer, prompts, 4, transfer_engine=self.engine, **options)
        self.assertEqual(actual, expected)
