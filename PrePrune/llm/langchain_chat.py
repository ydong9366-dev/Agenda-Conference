import os
from typing import List, Union, Optional, Dict

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from PrePrune.llm.format import Message
from PrePrune.llm.llm import LLM
from PrePrune.llm.llm_registry import LLMRegistry
from PrePrune.llm.price import cost_count

@LLMRegistry.register('LangChainChat')
class LangChainChat(LLM):
    """
    基于 LangChain 封装的统一 LLM 客户端。
    """
    def __init__(self, model_name: str):
        self.model_name = model_name
        # 【修改点1】：初始化时设为空，避免多进程 Pickling 报错
        self._chat_model_instance = None 

    @property
    def chat_model(self):
        """
        【修改点2】：使用 property 属性进行延迟初始化（Lazy Initialization）。
        只有在第一次真正调用大模型时，才会在当前进程中实例化 LangChain 客户端。
        """
        if self._chat_model_instance is None:
            self._chat_model_instance = self._init_langchain_llm()
        return self._chat_model_instance

    def _init_langchain_llm(self):
        """利用 LangChain 原生类初始化模型，自带网络错误重试机制"""

        # 为了和原有模型区分，后续配置使用 "lc-" 前缀（例如 "lc-gpt-4o"）
        # 这里将其去掉以获取真实的模型名
        actual_model_name = self.model_name.replace("lc-", "")

        if actual_model_name.startswith("deepseek"):
            return ChatOpenAI(
                api_key=os.getenv("DEPSEEK_API_KEY", "your-default-key"),
                base_url="https://api.deepseek.com",
                model=actual_model_name,
                max_retries=3,
                max_tokens=8192,
                temperature=0.7
            )
        elif actual_model_name.startswith("qwen"):
            return ChatOpenAI(
                api_key=os.environ["QWEN_API_KEY"],
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                model=actual_model_name,
                max_retries=3,
                max_tokens=8192,
                temperature=0.7
            )
        elif actual_model_name.startswith("glm"):
            return ChatOpenAI(
                api_key=os.getenv("GLM_API_KEY", "your-default-key"),
                base_url="https://open.bigmodel.cn/api/paas/v4/",
                model=actual_model_name,
                max_retries=3,
                max_tokens=8192,
                temperature=0.7
            )
        elif actual_model_name.startswith("gemini"):
            return ChatGoogleGenerativeAI(
                api_key=os.getenv("GEMINI_API_KEY", "your-default-key"),
                model=actual_model_name,
                max_retries=3,
                max_output_tokens=8192,
                temperature=0.7
            )
        else:
            return ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY", "your-default-key"),
                model=actual_model_name,
                max_retries=3,
                max_tokens=8192,
                temperature=0.7
            )

    def _convert_messages(self, messages: List[Union[Message, Dict]]) -> list:
        """将原有框架的消息格式转换为 LangChain 的标准消息格式"""
        lc_messages = []
        for m in messages:
            role = m.get("role") if isinstance(m, dict) else m.role
            content = m.get("content") if isinstance(m, dict) else m.content
            
            if role == 'system':
                lc_messages.append(SystemMessage(content=content))
            elif role == 'user':
                lc_messages.append(HumanMessage(content=content))
            elif role == 'assistant':
                lc_messages.append(AIMessage(content=content))
        return lc_messages

    def gen(self, messages: List[Union[Message, Dict]], max_tokens: Optional[int] = None, temperature: Optional[float] = None, num_comps: Optional[int] = None) -> Union[List[str], str]:
        lc_messages = self._convert_messages(messages)
        actual_model_name = self.model_name.replace("lc-", "")

        try:
            # LangChain 的 invoke 不接受 max_tokens/temperature 作为直接参数
            # 这些已在初始化时配置
            response = self.chat_model.invoke(lc_messages)
            # 统计花费
            prompt_text = "".join([m.content for m in lc_messages])
            cost_count(prompt_text, response.content, actual_model_name)
            return response.content
        except Exception as e:
            print(f"\n[❌ 决策节点调用出错]: {e}\n")
            return "I am sorry, I cannot make a decision."

    async def agen(self, messages: List[Union[Message, Dict]], max_tokens: Optional[int] = None, temperature: Optional[float] = None, num_comps: Optional[int] = None) -> Union[List[str], str]:
        lc_messages = self._convert_messages(messages)
        actual_model_name = self.model_name.replace("lc-", "")

        try:
            # LangChain 的 ainvoke 不接受 max_tokens/temperature 作为直接参数
            # 这些已在初始化时配置
            response = await self.chat_model.ainvoke(lc_messages)
            # 统计花费
            prompt_text = "".join([m.content for m in lc_messages])
            cost_count(prompt_text, response.content, actual_model_name)
            return response.content
        except Exception as e:
            print(f"\n[❌ 决策节点异步调用出错]: {e}\n")
            return "I am sorry, I cannot make a decision."