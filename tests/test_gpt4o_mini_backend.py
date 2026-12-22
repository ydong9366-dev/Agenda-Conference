import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PrePrune.llm.model_config import get_client_config
from PrePrune.llm.price import cal_token, cost_count
from PrePrune.utils.globals import CompletionTokens, Cost, PromptTokens


chat_module = importlib.import_module("PrePrune.llm.gpt_chat")


class GPT4oMiniTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.counters = [Cost.instance(), PromptTokens.instance(), CompletionTokens.instance()]
        self.previous = [counter.value for counter in self.counters]
        for counter in self.counters:
            counter.reset()
        self.messages = [
            {"role": "system", "content": "Return one option letter."},
            {"role": "user", "content": "Choose A or B."},
        ]
        self.completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="A"))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=8),
        )
        self.config = {"api_key": "test-key", "base_url": "https://example.invalid/v1"}

    def tearDown(self):
        for counter, value in zip(self.counters, self.previous):
            counter.value = value

    def assert_request(self, request):
        self.assertEqual(request["model"], "gpt-4o-mini")
        self.assertEqual(request["messages"], self.messages)
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(request["max_tokens"], 1000)
        self.assertNotIn("extra_body", request)
        self.assertNotIn("input", request)
        self.assertEqual(PromptTokens.instance().value, 120)
        self.assertEqual(CompletionTokens.instance().value, 8)

    def test_sync_preserves_roles_and_usage(self):
        client = MagicMock()
        client.chat.completions.create.return_value = self.completion
        with patch.object(chat_module, "OpenAI", return_value=client) as factory, \
                patch.object(chat_module, "_client_kwargs", return_value=self.config):
            answer = chat_module.GPTChat("gpt-4o-mini").gen(self.messages, temperature=0)
        self.assertEqual(answer, "A")
        self.assert_request(client.chat.completions.create.call_args.kwargs)
        self.assertEqual(factory.call_args.kwargs["base_url"], self.config["base_url"])
        client.responses.create.assert_not_called()

    async def test_async_preserves_roles_and_usage(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=self.completion)
        client.responses.create = AsyncMock(return_value=SimpleNamespace(output_text="A"))
        with patch.object(chat_module, "AsyncOpenAI", return_value=client) as factory, \
                patch.object(chat_module, "_client_kwargs", return_value=self.config):
            answer = await chat_module.GPTChat("gpt-4o-mini").agen(self.messages, temperature=0)
        self.assertEqual(answer, "A")
        self.assert_request(client.chat.completions.create.call_args.kwargs)
        self.assertEqual(factory.call_args.kwargs["api_key"], "test-key")
        client.responses.create.assert_not_called()

    def test_cost_prefers_api_usage(self):
        with patch("PrePrune.llm.price.cal_token", side_effect=AssertionError("Do not estimate usage")):
            price, prompt, output = cost_count("ignored", self.completion, "gpt-4o-mini")
        self.assertEqual((prompt, output), (120, 8))
        self.assertAlmostEqual(price, (120 * 0.15 + 8 * 0.60) / 1_000_000)

    def test_fallback_tokenizer_matches_gpt4o(self):
        with patch("PrePrune.llm.price.tiktoken.encoding_for_model") as encoding:
            encoding.return_value.encode.return_value = [1, 2, 3]
            self.assertEqual(cal_token("gpt-4o-mini", "example"), 3)
            encoding.assert_called_once_with("gpt-4o-mini")

    def test_text_only_cost_fallback(self):
        with patch("PrePrune.llm.price.cal_token", side_effect=[120, 8]):
            price, prompt, output = cost_count("prompt", "answer", "gpt-4o-mini")
        self.assertEqual((prompt, output), (120, 8))
        self.assertAlmostEqual(price, (120 * 0.15 + 8 * 0.60) / 1_000_000)

    def test_qwen_usage_accounting_unchanged(self):
        price, prompt, output = cost_count("prompt", self.completion, "qwen-plus")
        self.assertEqual((prompt, output), (120, 8))
        self.assertAlmostEqual(price, (120 * 0.8 + 8 * 2) / 1_000_000)

    def test_openai_environment_routing(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "OPENAI_BASE_URL": self.config["base_url"]}):
            self.assertEqual(get_client_config("gpt-4o-mini"), self.config)


if __name__ == "__main__":
    unittest.main()
