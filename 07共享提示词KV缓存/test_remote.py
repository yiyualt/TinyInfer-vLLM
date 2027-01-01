"""两个独立推理实例共享 KV 目录，使用各自的物理块表。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from unittest.mock import patch

import torch

from generate import Scheduler, prompt_block_keys
from test_generate import CountingModel, NumberTokenizer


@unittest.skipUnless(
    torch.cuda.device_count() >= 2 and find_spec("tinymooncake"), "需要两张 CUDA 卡和 TinyMooncake"
)
class RemoteTests(unittest.TestCase):
    def setUp(self):
        from tinymooncake import KVDirectory

        self.directory = KVDirectory()
        self.a = self.scheduler("left", CountingModel().to("cuda:0"), 5)
        self.b = self.scheduler("right", CountingModel().to("cuda:1"), 6)

    def scheduler(self, name, model, capacity):
        return Scheduler(
            model,
            NumberTokenizer(),
            block_size=2,
            num_blocks=capacity,
            kv_directory=self.directory,
            instance_id=name,
            model_id="numbers",
        )

    def test_local_then_remote_then_uncached(self):
        self.b.generate_batch(["6 7"], 1)
        self.b.generate_batch(["1 2"], 1)
        self.a.generate_batch(["1 2 3 4 5"], 1)
        self.assertEqual(self.b.generate_batch(["1 2 3 4 6"], 2), ["7 8"])
        self.assertEqual(self.b.model.inputs[-2], [[6]])
        self.assertEqual(self.b.model.histories[-1], [[1, 2, 3, 4, 6, 7]])
        self.assertEqual(self.b.remote_prompt_tokens, 2)
        key = prompt_block_keys([1, 2, 3, 4], 2)[1]
        locations = self.directory.locations("numbers", key)
        self.assertNotEqual(locations["left"], locations["right"])
        self.a.disconnect()
        self.assertEqual(self.directory.locations("numbers", key), {"right": locations["right"]})
        self.assertEqual(self.b.generate_batch(["1 2 3 4"], 1), ["5"])
        self.assertEqual(self.b.remote_prompt_tokens, 2)
        self.assertEqual(self.b.model.writes[-1], 0)

    def test_eviction_removes_stale_replica(self):
        self.a.generate_batch(["1 2 3 4 5 6 7 8 2 3"], 1)
        first = prompt_block_keys([1, 2], 2)[0]
        self.assertEqual(self.directory.locations("numbers", first), {"left": 0})
        # 替换所有物理块，避免依赖同一轮内多个闲置块的淘汰顺序。
        self.a.generate_batch(["5 6 7 8 1 2 3 4 5 6"], 1)
        self.assertEqual(self.directory.locations("numbers", first), {})
        self.assertEqual(self.b.generate_batch(["1 2 3 4 5"], 1), ["6"])
        self.assertEqual(self.b.remote_prompt_tokens, 0)
        self.assertEqual(self.b.model.inputs, [[[1, 2, 3, 4, 5]]])

    def test_failed_read_retries_without_publishing(self):
        self.a.generate_batch(["1 2 3"], 1)
        rid = self.b.add_request("1 2 5", 1)
        fetch = self.b.pool.instance.fetch

        def fail(*args):
            fetch(*args)
            raise RuntimeError("fetch failed")

        with (
            patch.object(self.b.pool.instance, "fetch", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "fetch failed"),
        ):
            self.b.step()
        key = prompt_block_keys([1, 2], 2)[0]
        self.assertEqual(self.directory.locations("numbers", key), {"left": 0})
        self.assertEqual(self.b.pool.num_free_blocks, 6)
        self.assertEqual(self.b.remote_prompt_tokens, 0)
        self.assertEqual(self.b.step(), {rid: "6"})
        self.assertEqual(self.b.remote_prompt_tokens, 2)

    @torch.inference_mode()
    def test_qwen_matches_independent_generation(self):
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
        replica = deepcopy(model).to("cuda:1")
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        options = {"block_size": 2, "num_blocks": 16}
        baseline = Scheduler(replica, tokenizer, **options)
        options.update(kv_directory=self.directory, model_id="qwen-test")
        left = Scheduler(model, tokenizer, **options, instance_id="prefilled")
        right = Scheduler(replica, tokenizer, **options, instance_id="fresh")
        left.generate_batch(["1 2 3 4 5 6"], 1)
        prompts = ["1 2 3 4 5 6", "1 2 3 4 7", "8 9 10"]
        self.assertEqual(right.generate_batch(prompts, 4), baseline.generate_batch(prompts, 4))
        self.assertEqual(right.remote_prompt_tokens, 6)
