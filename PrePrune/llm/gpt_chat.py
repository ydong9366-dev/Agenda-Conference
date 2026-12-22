from typing import Dict
import os
import math
from typing import List, Union, Optional

from httpx import Timeout
from openai import OpenAI, AsyncOpenAI, APIConnectionError, APITimeoutError, RateLimitError, InternalServerError
from tenacity import retry, wait_random_exponential, stop_after_attempt, retry_if_exception_type

from PrePrune.llm.format import Message
from PrePrune.llm.llm import LLM
from PrePrune.llm.llm_registry import LLMRegistry
from PrePrune.llm.price import cost_count
from PrePrune.llm.model_config import get_client_config
from PrePrune.llm.model_names import get_model_name


def _client_kwargs(model: str) -> dict[str, str]:
    return get_client_config(model)


def _deepseek_timeout():
    seconds = float(os.getenv("DEEPSEEK_READ_TIMEOUT", "100"))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("DEEPSEEK_READ_TIMEOUT must be finite and positive")
    return Timeout(100.0, connect=15.0, read=seconds)

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
async def achat(
        model: str = get_model_name("glm"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = AsyncOpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = await client.chat.completions.create(
            model=model,
            messages=msg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        prompt_text = "".join([item.get("content", "") for item in msg])
        response_text = completion.choices[0].message.content
        cost_count(prompt_text, completion, model)

        return response_text

    except Exception as e:
        print(f"[achat] Error: {str(e)}")
        return None

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
def chat(
        model: str = get_model_name("glm"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = OpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = client.chat.completions.create(
            model=model,
            messages=msg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        prompt_text = "".join([item.get("content", "") for item in msg])
        response_text = completion.choices[0].message.content
        cost_count(prompt_text, completion, model)

        return response_text

    except Exception as e:
        print(f"[chat] Error: {str(e)}")
        return None

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
async def qwen_achat(
        model: str = get_model_name("qwen"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    try:
        client = AsyncOpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = await client.chat.completions.create(
            model=model,
            messages=msg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            extra_body={"enable_thinking": False},
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        response_text = completion.choices[0].message.content

        cost_count(prompt_text, completion, model)
        return response_text

    except Exception as e:
        print(f"[qwen_achat] Error: {e}")
        return ""


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
def qwen_chat(
        model: str = get_model_name("qwen"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = OpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = client.chat.completions.create(
            model=model,
            messages=msg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            extra_body={"enable_thinking": False},
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        response_text = completion.choices[0].message.content

        cost_count(prompt_text, completion, model)
        return response_text

    except Exception as e:
        print(f"[qwen_chat] Error: {e}")
        return ""

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
async def gemini_achat(
        model: str = get_model_name("gemini"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = AsyncOpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = await client.chat.completions.create(
            model=model,
            messages=msg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        response_text = completion.choices[0].message.content

        cost_count(prompt_text, completion, model)

        return response_text

    except Exception as e:
        print(f"[gemini_achat] Error: {e}")
        return ""

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
def gemini_chat(
        model: str = get_model_name("gemini"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = OpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = client.chat.completions.create(
            model=model,
            messages=msg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        response_text = completion.choices[0].message.content

        cost_count(prompt_text, completion, model)

        return response_text

    except Exception as e:
        print(f"[gemini_chat] Error: {e}")
        return ""

@retry(wait=wait_random_exponential(max=10), stop=stop_after_attempt(2),
       retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)),
       reraise=True)
async def deepseek_achat(
        model: str = get_model_name("deepseek"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = AsyncOpenAI(
            **_client_kwargs(model),
            timeout=_deepseek_timeout(), max_retries=0
        )

        completion = await client.chat.completions.create(
            model=model,
            messages=msg,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **({"extra_body": {"thinking": {"type": "disabled"}}}
               if model.lower() == "deepseek-v3.2" else {}),
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        cost_count(prompt_text, completion, model)
        return _deepseek_response_text(completion, model, max_tokens)

    except Exception as e:
        print(f"[deepseek_achat] Error: {e}")
        raise


def _deepseek_response_text(completion, model, max_tokens):
    choice = completion.choices[0] if completion.choices else None
    content = choice.message.content if choice else None
    if content is None or not content.strip() or content.strip() == "None":
        usage = getattr(completion, "usage", None)
        raise RuntimeError(
            f"DeepSeek returned empty content: model={model}, "
            f"finish_reason={getattr(choice, 'finish_reason', None)}, "
            f"max_tokens={max_tokens}, "
            f"completion_tokens={getattr(usage, 'completion_tokens', None)}, "
            f"reasoning_chars={len(getattr(choice.message, 'reasoning_content', None) or '') if choice else 0}"
        )
    return content

@retry(wait=wait_random_exponential(max=10), stop=stop_after_attempt(2),
       retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)),
       reraise=True)
def deepseek_chat(
        model: str = get_model_name("deepseek"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    try:
        client = OpenAI(
            **_client_kwargs(model),
            timeout=_deepseek_timeout(), max_retries=0
        )

        completion = client.chat.completions.create(
            model=model,
            messages=msg,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **({"extra_body": {"thinking": {"type": "disabled"}}}
               if model.lower() == "deepseek-v3.2" else {}),
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        cost_count(prompt_text, completion, model)
        return _deepseek_response_text(completion, model, max_tokens)

    except Exception as e:
        print(f"[deepseek_chat] Error: {e}")
        raise

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
async def kimi_achat(
        model: str = get_model_name("kimi"),
        msg: List[Dict] = None,
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_tokens: int = 2048,
):
    if msg is None:
        msg = []

    try:
        client = AsyncOpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = await client.chat.completions.create(
            model=model,
            messages=msg,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        response_text = completion.choices[0].message.content

        cost_count(prompt_text, completion, model)
        return response_text

    except Exception as e:
        print(f"[kimi_achat] Error: {e}")
        return ""

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
def kimi_chat(
        model: str = get_model_name("kimi"),
        msg: List[Dict] = None,
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_tokens: int = 2048,
):
    if msg is None:
        msg = []

    try:
        client = OpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        completion = client.chat.completions.create(
            model=model,
            messages=msg,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

        prompt_text = "".join([m.get("content", "") for m in msg])
        response_text = completion.choices[0].message.content

        cost_count(prompt_text, completion, model)
        return response_text

    except Exception as e:
        print(f"[kimi_chat] Error: {e}")
        return ""

# OpenAI
def _responses_kwargs(model, messages, temperature, max_tokens):
    request = dict(model=model, input=messages, max_output_tokens=max_tokens)
    if model != "gpt-5-mini":
        request["temperature"] = temperature
    return request


def _responses_text(response, messages, model):
    usage = getattr(response, "usage", None)
    details = getattr(usage, "output_tokens_details", None)
    status = getattr(response, "status", None)
    reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
    text = response.output_text or ""
    print(
        f"[OpenAI Response] model={model} id={getattr(response, 'id', None)} "
        f"status={status} incomplete_reason={reason} "
        f"input_tokens={getattr(usage, 'input_tokens', None)} "
        f"output_tokens={getattr(usage, 'output_tokens', None)} "
        f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)} "
        f"output_chars={len(text)}"
    )
    prompt = "\n".join(m.get("content", "") for m in messages)
    try:
        cost_count(prompt, response, model)
    except Exception as error:
        print(f"[OpenAI Response] cost_count skipped: {error}")
    if status not in (None, "completed") or not text.strip():
        print(f"[OpenAI Response Warning] model={model}: incomplete or empty answer")
        return ""
    return text


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
async def openai_achat(
        model: str = get_model_name("gpt"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    if model == "gpt-4o-mini":
        return await achat(
            model=model, msg=msg, temperature=temperature, max_tokens=max_tokens
        )

    try:
        client = AsyncOpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        response = await client.responses.create(
            **_responses_kwargs(model, msg, temperature, max_tokens)
        )
        return _responses_text(response, msg, model)

    except Exception as e:
        print(f"[openai_achat] Error (model={model}): {e}")
        return ""

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(5))
def openai_chat(
        model: str = get_model_name("gpt"),
        msg: List[Dict] = None,
        temperature: float = 0.9,
        top_p: float = 0.7,
        max_tokens: int = 10000,
):
    if msg is None:
        msg = []

    if model == "gpt-4o-mini":
        return chat(
            model=model, msg=msg, temperature=temperature,
            top_p=top_p, max_tokens=max_tokens,
        )

    try:
        client = OpenAI(
            **_client_kwargs(model),
            timeout=Timeout(100.0)
        )

        response = client.responses.create(
            **_responses_kwargs(model, msg, temperature, max_tokens)
        )
        return _responses_text(response, msg, model)

    except Exception as e:
        print(f"[openai_chat] Error: {e}")
        return ""

@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name
        if model_name == "gpt-5-mini" or model_name.lower() == "deepseek-v3.2":
            self.DEFAULT_MAX_TOKENS = 8192

    async def agen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE

        conv_messages = []
        for m in messages:
            if isinstance(m, dict):
                conv_messages.append(m)
            else:
                conv_messages.append({"role": m.role, "content": m.content})

        if self.model_name.startswith("glm"):
            return await achat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )

        elif self.model_name.startswith("qwen"):
            return await qwen_achat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("gemini"):
            return await gemini_achat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("deepseek"):
            return await deepseek_achat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("kimi"):
            return await kimi_achat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("gpt"):
            return await openai_achat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")

    def gen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE

        conv_messages = []
        for m in messages:
            if isinstance(m, dict):
                conv_messages.append(m)
            else:
                conv_messages.append({"role": m.role, "content": m.content})

        if self.model_name.startswith("glm"):
            res = chat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )

        elif self.model_name.startswith("qwen"):
            res = qwen_chat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("gemini"):
            res = gemini_chat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("deepseek"):
            res = deepseek_chat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("kimi"):
            res = kimi_chat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
        elif self.model_name.startswith("gpt"):
            res = openai_chat(
                model=self.model_name,
                msg=conv_messages,
                max_tokens=max_tokens,
                temperature=temperature
            )

        else:
            raise ValueError(f"Unsupported model: {self.model_name}")

        if res is None:
            return ""

        if isinstance(res, tuple):
            return res[0] if len(res) > 0 else ""

        return res
