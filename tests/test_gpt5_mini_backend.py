import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PrePrune.llm.price import cost_count
from PrePrune.utils.globals import CompletionTokens, Cost, PromptTokens


module = importlib.import_module("PrePrune.llm.gpt_chat")


class GPT5MiniTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.counters = [Cost.instance(), PromptTokens.instance(), CompletionTokens.instance()]
        self.previous = [c.value for c in self.counters]
        for counter in self.counters:
            counter.reset()
        self.messages = [{"role": "system", "content": "Return Python code."},
                         {"role": "user", "content": "Implement inc."}]
        self.response = SimpleNamespace(
            id="test-response", status="completed", incomplete_details=None,
            output_text="def inc(x): return x+1",
            usage=SimpleNamespace(input_tokens=120, output_tokens=300,
                                  output_tokens_details=SimpleNamespace(reasoning_tokens=260)),
        )
        self.config = {"api_key": "test", "base_url": "https://example.invalid/v1"}

    def tearDown(self):
        for counter, value in zip(self.counters, self.previous):
            counter.value = value

    def check_request(self, kwargs, budget):
        self.assertEqual(kwargs["input"], self.messages)
        self.assertEqual(kwargs["max_output_tokens"], budget)
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(PromptTokens.instance().value, 120)
        self.assertEqual(CompletionTokens.instance().value, 300)

    def test_sync_default_budget_and_roles(self):
        client = MagicMock()
        client.responses.create.return_value = self.response
        with patch.object(module, "OpenAI", return_value=client), \
                patch.object(module, "_client_kwargs", return_value=self.config):
            answer = module.GPTChat("gpt-5-mini").gen(self.messages, temperature=0)
        self.assertEqual(answer, self.response.output_text)
        self.check_request(client.responses.create.call_args.kwargs, 8192)
        self.assertEqual(module.GPTChat("qwen-plus").DEFAULT_MAX_TOKENS, 1000)

    async def test_async_explicit_budget(self):
        client = MagicMock()
        client.responses.create = AsyncMock(return_value=self.response)
        with patch.object(module, "AsyncOpenAI", return_value=client), \
                patch.object(module, "_client_kwargs", return_value=self.config):
            answer = await module.GPTChat("gpt-5-mini").agen(self.messages, max_tokens=4096)
        self.assertEqual(answer, self.response.output_text)
        self.check_request(client.responses.create.call_args.kwargs, 4096)

    def test_incomplete_response_is_logged_and_counted(self):
        self.response.status = "incomplete"
        self.response.incomplete_details = SimpleNamespace(reason="max_output_tokens")
        with patch("builtins.print") as log:
            answer = module._responses_text(self.response, self.messages, "gpt-5-mini")
        self.assertEqual(answer, "")
        self.assertEqual(CompletionTokens.instance().value, 300)
        output = " ".join(str(call) for call in log.call_args_list)
        self.assertIn("max_output_tokens", output)
        self.assertIn("reasoning_tokens=260", output)

    def test_responses_usage_includes_reasoning(self):
        with patch("PrePrune.llm.price.cal_token", side_effect=AssertionError("No estimate")):
            price, prompt, output = cost_count("ignored", self.response, "gpt-5-mini")
        self.assertEqual((prompt, output), (120, 300))
        self.assertAlmostEqual(price, (120 * .25 + 300 * 2) / 1_000_000)

    def test_missing_usage_falls_back_to_visible_text(self):
        self.response.usage = None
        with patch("PrePrune.llm.price.cal_token", side_effect=[120, 40]):
            _, prompt, output = cost_count("prompt", self.response, "gpt-5-mini")
        self.assertEqual((prompt, output), (120, 40))
