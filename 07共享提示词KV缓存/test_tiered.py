"""两张 GPU 上验证本地显存池和二级缓存。"""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import torch

from generate import Scheduler, prompt_block_keys
from test_generate import CountingModel, NumberTokenizer


@unittest.skipUnless(torch.cuda.device_count() >= 2 and find_spec("tinymooncake"), "需要双卡和 TinyMooncake")
class TieredTests(unittest.TestCase):
    def scheduler(self, local=2, secondary=2, **options):
        from tinymooncake import HBMTier

        self.tier = HBMTier("cuda:1", secondary)
        return Scheduler(
            CountingModel(),
            NumberTokenizer(),
            block_size=2,
            num_blocks=local,
            cache_tier=self.tier,
            **options,
        )

    def test_alternating_full_pools(self):
        s = self.scheduler()
        for i in range(6):
            prompt, answer = ("1 2 3 4", "5") if i % 2 == 0 else ("2 3 4 5", "6")
            self.assertEqual(s.generate_batch([prompt], 1), [answer])
            self.assertEqual(s.pool.num_free_blocks, 2)
            self.assertEqual(len(self.tier), 0 if i == 0 else 2)
        self.assertEqual(s.model.writes, [4, 4, 0, 0, 0, 0])
        self.assertEqual(self.tier.restores, 8)
        self.assertEqual(self.tier.evictions, 0)
        self.assertEqual(s.skipped_prompt_tokens, 12)

    def test_partial_hit_and_peer_directory(self):
        from tinymooncake import KVDirectory

        directory = KVDirectory()
        s = self.scheduler(kv_directory=directory, instance_id="a", model_id="demo")
        s.generate_batch(["1 2 3 4"], 1)
        s.generate_batch(["5 6"], 1)
        key = prompt_block_keys([1, 2, 3, 4], 2)[1]
        self.assertIn(key, self.tier)
        self.assertEqual(directory.locations("demo", key), {})
        self.assertEqual(s.generate_batch(["1 2 3 4"], 1), ["5"])
        self.assertIn("a", directory.locations("demo", key))
        self.assertEqual(s.model.writes[-1], 0)
        self.assertEqual(self.tier.restores, 1)
        s.disconnect()

    def test_active_block_is_not_replaced(self):
        s = self.scheduler(local=3)
        a = s.add_request("1", 4)
        self.assertEqual(s.step(), {})
        block = s.pool.block_table(a)[0]
        s.add_request("4 5", 1)
        s.step()
        s.add_request("6 7", 1)
        s.step()
        self.assertEqual(s.pool.block_table(a)[0], block)
        self.assertEqual(s.step(), {a: "2 3 4 5"})
        self.assertEqual(s.pool.num_free_blocks, 3)
        self.assertEqual(self.tier.spills, 1)

    def test_evicted_prefix_is_recomputed(self):
        s = self.scheduler(local=1, secondary=1)
        for prompt in ("1 2", "3 4", "5 6", "1 2"):
            s.generate_batch([prompt], 1)
        self.assertEqual(s.model.writes, [2, 2, 2, 2])
        self.assertEqual(self.tier.evictions, 2)

    def test_transfer_failure_does_not_leak_or_publish_partial_data(self):
        s = self.scheduler()
        s.generate_batch(["1 2 3 4"], 1)
        s.generate_batch(["5 6 7 8"], 1)
        rid = s.add_request("1 2 3 4", 1)
        submit = self.tier.engine.transfer_blocks_async

        def fail_read(src, dst, pairs):
            if src is self.tier.storage:
                raise RuntimeError("read failed")
            return submit(src, dst, pairs)

        with (
            patch.object(self.tier.engine, "transfer_blocks_async", side_effect=fail_read),
            self.assertRaisesRegex(RuntimeError, "read failed"),
        ):
            s.step()
        self.assertEqual(s.pool.num_free_blocks, 2)
        self.assertEqual(s.pool.block_table(rid), ())
        self.assertEqual(s.step(), {rid: "5"})
        self.assertEqual(s.model.writes[-1], 0)

    @torch.inference_mode()
    def test_qwen_matches_default(self):
        from tinymooncake import HBMTier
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
        model = Qwen2ForCausalLM(config).eval().to("cuda:0")
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        tier = HBMTier("cuda:1", 3)
        s = Scheduler(model, tokenizer, block_size=2, num_blocks=3, cache_tier=tier)
        baseline = Scheduler(model, tokenizer, block_size=2, num_blocks=3)
        for prompt, count in [("1 2 3 4", 3), ("6 7 8 9 10 11", 1), ("1 2 3 4", 3)]:
            self.assertEqual(s.generate_batch([prompt], count), baseline.generate_batch([prompt], count))
        self.assertEqual(tier.restores, 2)
        self.assertEqual(s.skipped_prompt_tokens, 3)
