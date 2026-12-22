from typing import Optional

from class_registry import ClassRegistry

from PrePrune.llm.llm import LLM
from PrePrune.llm.model_names import DEFAULT_MODEL_NAME


class LLMRegistry:
    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        return cls.registry.register(*args, **kwargs)
    
    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, model_name: Optional[str] = None) -> LLM:
        if model_name is None or model_name=="":
            model_name = DEFAULT_MODEL_NAME

        if model_name == 'mock':
            model = cls.registry.get(model_name)
        elif model_name.startswith('lc-'):
            # 【新增逻辑】：如果是 lc- 开头，走我们新的 LangChain 客户端
            model = cls.registry.get('LangChainChat', model_name)
        else: 
            # 否则保持原样，走老的 GPTChat 逻辑
            model = cls.registry.get('GPTChat', model_name)

        return model
