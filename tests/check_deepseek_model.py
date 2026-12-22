import os
import sys
import types

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# gpt_chat.py imports these dependencies at module import time. This script only
# checks model routing and does not call the real DeepSeek API, so lightweight
# stubs keep it runnable even when optional dependencies are not installed.
if "openai" not in sys.modules:
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = object
    fake_openai.AsyncOpenAI = object
    sys.modules["openai"] = fake_openai

if "class_registry" not in sys.modules:
    fake_class_registry = types.ModuleType("class_registry")

    class ClassRegistry:
        def __init__(self):
            self._items = {}

        def register(self, name):
            def decorator(cls):
                self._items[name] = cls
                return cls
            return decorator

        def get(self, name, *args, **kwargs):
            return self._items[name](*args, **kwargs)

        def get_class(self, name):
            return self._items[name]

        def keys(self):
            return self._items.keys()

        def __contains__(self, name):
            return name in self._items

    fake_class_registry.ClassRegistry = ClassRegistry
    sys.modules["class_registry"] = fake_class_registry

fake_price = types.ModuleType("PrePrune.llm.price")
fake_price.cost_count = lambda *args, **kwargs: None
sys.modules["PrePrune.llm.price"] = fake_price

import PrePrune.llm.gpt_chat as gpt_chat
from PrePrune.llm.llm_registry import LLMRegistry


def check_model(model_name: str):
    captured = {}
    original_deepseek_chat = gpt_chat.deepseek_chat

    def fake_deepseek_chat(model, msg, temperature, max_tokens, **kwargs):
        captured["model"] = model
        captured["msg"] = msg
        captured["temperature"] = temperature
        captured["max_tokens"] = max_tokens
        return "mock response"

    try:
        gpt_chat.deepseek_chat = fake_deepseek_chat
        llm = LLMRegistry.get(model_name)
        response = llm.gen(
            [{"role": "user", "content": "hello"}],
            temperature=0.3,
            max_tokens=123,
        )
    finally:
        gpt_chat.deepseek_chat = original_deepseek_chat

    print("=" * 60)
    print(f"Input llm_name: {model_name}")
    print(f"LLM instance class: {llm.__class__.__name__}")
    print(f"LLM instance model_name: {llm.model_name}")
    print(f"Model passed to deepseek_chat(): {captured.get('model')}")
    print(f"Mock response: {response}")
    print("=" * 60)

    return captured.get("model")


if __name__ == "__main__":
    deepseek_chat_model = check_model("deepseek-chat")
    deepseek_reasoner_model = check_model("deepseek-reasoner")

    print("\nSummary:")
    print(f"deepseek-chat uses model: {deepseek_chat_model}")
    print(f"deepseek-reasoner uses model: {deepseek_reasoner_model}")
