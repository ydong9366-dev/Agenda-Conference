import random
import re
from typing import Union, List, Any

from PrePrune.prompt.prompt_set_registry import PromptSetRegistry
from PrePrune.prompt.mmlu_prompt_set import MMLUPromptSet

@PromptSetRegistry.register('langchain_mmlu')
class LangChainMMLUPromptSet(MMLUPromptSet):
    """
    基于 LangChain 架构重构的 MMLU 提示词集。
    继承原有 MMLU 的所有角色、领域知识和模板，使用无依赖冲突的纯正则提取。
    """
    def __init__(self):
        super().__init__()

    def postprocess_answer(self, answer: Union[str, List[Any]]) -> str:
        """
        覆盖父类的 postprocess_answer，使用精准正则进行解析
        """
        # 1. 列表扁平化处理 (保留你原有的防错机制)
        if isinstance(answer, (list, tuple)):
            picked = ""
            for item in answer:
                if item is None:
                    continue
                if isinstance(item, (list, tuple)):
                    if len(item) == 0:
                        continue
                    item = item[0]
                s = "" if item is None else str(item)
                if s.strip():
                    picked = s
                    break
            answer = picked

        if answer is None:
            return random.choice(["A", "B", "C", "D"])

        s = str(answer).strip()
        s = s.replace("<|begin_of_box|>", " ").replace("<|end_of_box|>", " ")

        # 2. 精准匹配 (优先匹配 Option A 这种标准格式)
        m = re.search(r'(?i)(?:option\b\s*[:\.]?\s*)?([A-Da-d])(?![A-Za-z0-9])', s)
        if m:
            return m.group(1).upper()

        # 3. 兜底匹配 (极其宽松的回退机制，防止系统崩溃)
        m = re.search(r'([A-Da-d])', s)
        if m:
            return m.group(1).upper()

        # 4. 终极盲猜
        return random.choice(["A", "B", "C", "D"])