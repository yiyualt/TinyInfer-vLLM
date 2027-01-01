"""两张 GPU 交替服务同一对话，验证历史与 KV 复用。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from unittest.mock import patch

import torch

from generate import Scheduler
from test_generate import CountingModel, NumberTokenizer


@unittest.skipUnless(torch.cuda.device_count() >= 2 and find_spec("tinymooncake"), "需要双卡和 TinyMooncake")
class ReuseTests(unittest.TestCase):
    def setUp(self):
        from tinymooncake import ConversationCache

        self.cache = ConversationCache()
        options = {
            "block_size": 2,
            "num_blocks": 16,
            "prefill_chunk_size": 3,
            "conversation_cache": self.cache,
            "model_id": "numbers",
        }
        self.a = Scheduler(CountingModel().to("cuda:0"), NumberTokenizer(), instance_id="left", **options)
        self.b = Scheduler(CountingModel().to("cuda:1"), NumberTokenizer(), instance_id="right", **options)

    def reply(self, engine, message, limit, chat="chat"):
        engine.add_turn(chat, message, limit)
        return list(engine.stream())[-1].text

    def test_prompt_and_answer_follow_chat(self):
        self.assertEqual(self.reply(self.a, "3", 4), "2 3 4 5")
        self.assertEqual(self.reply(self.b, "7", 2), "2 3")
        self.assertEqual(self.b.model.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1, 2]])
        self.assertEqual((self.b.remote_prompt_tokens, self.b.prefill_tokens), (6, 4))
        self.assertEqual(self.b.model.inputs[:2], [[[5, 0, 7]], [[1]]])
        # 返回首卡，前 6 个 token 已在本地，只需获取下一轮补满的两个块。
        self.assertEqual(self.reply(self.a, "6", 1), "2")
        self.assertEqual(self.a.remote_prompt_tokens, 4)
        self.assertEqual(self.a.skipped_prompt_tokens, 10)
        self.assertEqual(self.a.model.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1, 2, 3, 0, 6, 1]])

    def test_peer_disappears_between_lookup_and_copy(self):
        self.reply(self.a, "3", 4)
        instance = self.b.pool.instance
        fetch = instance.fetch

        def evict(keys, targets):
            self.a.disconnect()
            return fetch(keys, targets)

        with patch.object(instance, "fetch", side_effect=evict):
            self.assertEqual(self.reply(self.b, "7", 1), "2")
        self.assertEqual(self.b.remote_prompt_tokens, 0)
        self.assertEqual(self.b.prefill_tokens, 10)
        self.assertEqual(self.b.model.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1]])
        self.assertTrue(all(len(row[0]) <= 3 for row in self.b.model.inputs))

    def test_retokenization_only_reuses_contiguous_prefix(self):
        self.reply(self.a, "3", 4)
        render = self.b.tokenizer.apply_chat_template

        def changed(messages, **kwargs):
            tokens = render(messages, **kwargs)
            tokens[2] = 6
            return tokens

        with patch.object(self.b.tokenizer, "apply_chat_template", changed):
            self.reply(self.b, "7", 1)
        self.assertEqual(self.b.remote_prompt_tokens, 2)
        self.assertEqual(self.b.model.histories[-1], [[0, 3, 6, 2, 3, 4, 5, 0, 7, 1]])

    def test_cross_instance_cancel_and_close(self):
        self.reply(self.a, "3", 2)
        request = self.a.add_turn("chat", "4", 3)
        self.a.step()
        with self.assertRaises(ValueError):
            self.b.add_turn("chat", "5", 2)
        with self.assertRaises(ValueError):
            self.b.close_conversation("chat")
        self.assertTrue(self.a.cancel_request(request))
        self.assertEqual(self.reply(self.b, "7", 1), "2")
        self.assertEqual(self.b.model.histories[-1], [[0, 3, 1, 2, 3, 0, 7, 1]])
        self.assertTrue(self.a.close_conversation("chat"))
        self.assertEqual(self.reply(self.b, "6", 1), "2")
        self.assertEqual(self.b.model.histories[-1], [[0, 6, 1]])

    def test_read_failure_retries_without_duplicate_history(self):
        self.reply(self.a, "3", 4)
        with self.assertRaises(ValueError):
            self.b.add_turn("chat", "7", 1000)
        self.b.add_turn("chat", "7", 1)
        with (
            patch.object(self.b.pool.instance, "fetch", side_effect=RuntimeError("read failed")),
            self.assertRaisesRegex(RuntimeError, "read failed"),
        ):
            self.b.step()
        self.assertEqual(self.b.pool.num_free_blocks, 16)
        self.assertEqual(self.b.remote_prompt_tokens, 0)
        self.assertEqual(list(self.b.stream())[-1].text, "2")
        self.assertEqual(self.b.remote_prompt_tokens, 6)
        self.assertEqual(self.b.model.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1]])

    def test_same_prefix_different_requests(self):
        self.a.generate_batch(["1 2 3 4"], 1)
        self.assertEqual(self.b.generate_batch(["1 2 3 4", "1 2 3 4 6"], 1), ["5", "7"])
        self.assertEqual(self.b.remote_prompt_tokens, 4)
        self.assertEqual(self.b.prefill_tokens, 2)
        self.assertEqual(self.b.model.writes, [0, 1])

    @torch.inference_mode()
    def test_alternating_qwen_matches_recomputed_history(self):
        from tinymooncake import ConversationCache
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
        models = [model, deepcopy(model).to("cuda:1")]
        results = []
        for enabled in (False, True):
            cache = ConversationCache()
            engines = [
                Scheduler(
                    replica,
                    tokenizer,
                    block_size=2,
                    num_blocks=32,
                    prefill_chunk_size=3,
                    prefix_cache=enabled,
                    conversation_cache=cache,
                    model_id="qwen",
                    instance_id=f"gpu-{i}",
                )
                for i, replica in enumerate(models)
            ]
            outputs = []
            for engine, message in zip([*engines, engines[0]], ["3 4 5", "6 7", "8"]):
                engine.add_turn("session", message, 4)
                outputs.append([event.token_id for event in engine.stream()])
            results.append(outputs)
            self.assertEqual(engines[1].remote_prompt_tokens, 8 if enabled else 0)
        self.assertEqual(*results)
