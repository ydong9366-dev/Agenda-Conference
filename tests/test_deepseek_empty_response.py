import importlib
import unittest
import httpx
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from tenacity import stop_after_attempt, wait_none


chat = importlib.import_module("PrePrune.llm.gpt_chat")


def completion(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, reasoning_content="reasoning"),
            finish_reason=finish_reason,
        )],
        usage=SimpleNamespace(completion_tokens=1000),
    )


class DeepSeekEmptyResponseTests(unittest.IsolatedAsyncioTestCase):
    def test_sync_default_budget_and_explicit_override(self):
        with patch.object(chat, "deepseek_chat", return_value="answer") as call:
            model = chat.GPTChat("deepseek-V3.2")
            model.gen([])
            self.assertEqual(call.call_args.kwargs["max_tokens"], 8192)
            model.gen([], max_tokens=2048)
            self.assertEqual(call.call_args.kwargs["max_tokens"], 2048)
        self.assertEqual(chat.GPTChat("qwen-plus").DEFAULT_MAX_TOKENS, 1000)

    async def test_async_default_budget(self):
        with patch.object(chat, "deepseek_achat", new_callable=AsyncMock, return_value="answer") as call:
            await chat.GPTChat("deepseek-V3.2").agen([])
            self.assertEqual(call.call_args.kwargs["max_tokens"], 8192)

    def test_sync_empty_fails_without_repeating_cost(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [completion("", "length"), completion("answer")]
        call = chat.deepseek_chat.retry_with(wait=wait_none(), stop=stop_after_attempt(2))
        with patch.object(chat, "OpenAI", return_value=client), \
                patch.object(chat, "_client_kwargs", return_value={}), \
                patch.object(chat, "cost_count") as count:
            with self.assertRaises(RuntimeError):
                call(model="deepseek-V3.2", msg=[])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(count.call_count, 1)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["extra_body"],
                         {"thinking": {"type": "disabled"}})

    async def test_async_empty_fails_without_retry(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=[completion(None), completion("answer")])
        call = chat.deepseek_achat.retry_with(wait=wait_none(), stop=stop_after_attempt(2))
        with patch.object(chat, "AsyncOpenAI", return_value=client), \
                patch.object(chat, "_client_kwargs", return_value={}), \
                patch.object(chat, "cost_count") as count:
            with self.assertRaises(RuntimeError):
                await call(model="deepseek-V3.2", msg=[])
        self.assertEqual(count.call_count, 1)

    def test_exhaustion_preserves_diagnostics(self):
        client = MagicMock()
        client.chat.completions.create.return_value = completion(" ", "length")
        call = chat.deepseek_chat.retry_with(wait=wait_none(), stop=stop_after_attempt(2))
        with patch.object(chat, "OpenAI", return_value=client), \
                patch.object(chat, "_client_kwargs", return_value={}), \
                patch.object(chat, "cost_count"):
            with self.assertRaisesRegex(RuntimeError, "finish_reason=length, max_tokens=1000, completion_tokens=1000"):
                call(model="deepseek-V3.2", msg=[], max_tokens=1000)
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_request_exception_is_retried(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            chat.APITimeoutError(request=httpx.Request("POST", "https://example.invalid")),
            completion("answer")]
        call = chat.deepseek_chat.retry_with(wait=wait_none(), stop=stop_after_attempt(2))
        with patch.object(chat, "OpenAI", return_value=client), \
                patch.object(chat, "_client_kwargs", return_value={}), \
                patch.object(chat, "cost_count"):
            self.assertEqual(call(model="deepseek-V3.2", msg=[]), "answer")
        self.assertEqual(client.chat.completions.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()
