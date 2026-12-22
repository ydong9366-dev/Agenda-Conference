from typing import List, Any, Dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from PrePrune.graph.node import Node
from PrePrune.agents.agent_registry import AgentRegistry
from PrePrune.llm.llm_registry import LLMRegistry
from PrePrune.prompt.prompt_set_registry import PromptSetRegistry
from PrePrune.llm.price import cost_count

@AgentRegistry.register('LangChainAnalyzeAgent')
class LangChainAnalyzeAgent(Node):
    """
    基于 LangChain LCEL 语法重构的分析节点。
    """
    def __init__(self, id: str | None = None, role: str = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "LangChainAnalyzeAgent", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.prompt_set.get_analyze_constraint(self.role)

    def _process_inputs(self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict], **kwargs) -> tuple:
        """ 保持原有时空信息提取逻辑不变 """
        system_prompt = f"{self.constraint}" if self.role != 'Fake' else "You are a liar who only tells lies."
        user_prompt = f"The task is: {raw_inputs['task']}\n" if self.role != 'Fake' else self.prompt_set.get_adversarial_answer_prompt(raw_inputs['task'])
        
        if self.role == 'Fake':
            return system_prompt, user_prompt
            
        spatial_str = ""
        temporal_str = ""
        for agent_id, info in spatial_info.items():
            spatial_str += f"Agent {agent_id}, role is {info['role']}, output is:\n\n {info['output']}\n\n"
        for agent_id, info in temporal_info.items():
            temporal_str += f"Agent {agent_id}, role is {info['role']}, output is:\n\n {info['output']}\n\n"
            
        if spatial_str:
            user_prompt += f"At the same time, the outputs of other agents are as follows:\n\n{spatial_str} \n\n"
        if temporal_str:
            user_prompt += f"In the last round of dialogue, the outputs of other agents were: \n\n{temporal_str}"
            
        return system_prompt, user_prompt
                


    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        user_prompt += '\nIf you have not received any such knowledge or if you have already learned from previous experts and strongly agree with their views, output "ACCEPT" after the reasoning. Otherwise, do not output "ACCEPT" after the reasoning.'

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "{system_msg}"),
            ("user", "{user_msg}")
        ])
        output_parser = StrOutputParser()
        chain = prompt_template | self.llm.chat_model | output_parser
        
        try:
            response = chain.invoke({
                "system_msg": system_prompt, 
                "user_msg": user_prompt
            })
            # 【新增】：统计 Token 与花费
            actual_model_name = self.llm.model_name.replace("lc-", "")
            cost_count(system_prompt + user_prompt, response, actual_model_name)

        except Exception as e:
            # 【关键】：把底层网络或 API Key 报错打印出来！
            print(f"\n[❌ 节点执行出错]: {e}\n")
            response = "I am sorry, I do not have any information about this topic."

        return response

    async def _async_execute(self, input: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        user_prompt += '\nIf you have not received any such knowledge or if you have already learned from previous experts and strongly agree with their views, output "ACCEPT" after the reasoning. Otherwise, do not output "ACCEPT" after the reasoning.'

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "{system_msg}"),
            ("user", "{user_msg}")
        ])
        output_parser = StrOutputParser()
        chain = prompt_template | self.llm.chat_model | output_parser
        
        try:
            response = await chain.ainvoke({
                "system_msg": system_prompt, 
                "user_msg": user_prompt
            })
            # 【新增】：统计 Token 与花费
            actual_model_name = self.llm.model_name.replace("lc-", "")
            cost_count(system_prompt + user_prompt, response, actual_model_name)

        except Exception as e:
             # 【关键】：把底层网络或 API Key 报错打印出来！
            print(f"\n[❌ 节点异步执行出错]: {e}\n")
            response = "I am sorry, I do not have any information about this topic."

        return response
    def _execute_conclude(self, input, answer, Knowledge, role, **kwargs):
        """
        Conclude and summarize experience into structured memory (JSON format)
        注意：因为我们在 langchain_chat.py 中完美兼容了 gen() 方法，
        所以这里的原生代码无需修改，依然可以完美运行。
        """
        system_prompt = self.prompt_set.get_description(role)

        import json
        knowledge_schema_str = json.dumps(Knowledge, indent=2, ensure_ascii=False)

        user_prompt = f"""
        ## Task
        You are updating an agent's structured memory.

        Given the current memory (JSON schema) and a new answer,
        refine and update the memory by extracting only the most valuable and generalizable knowledge.

        ## Input
        Question:
        {input}

        Final Answer:
        {answer}

        Current Memory (JSON Schema):
        {knowledge_schema_str}

        ## Instructions
        1. DO NOT change the JSON structure (keys must remain exactly the same).
        2. Update the existing fields using the new answer.
        3. Keep only high-value, reusable knowledge.
        4. REMOVE redundant, duplicate, or low-information content.
        5. Prefer concise and general insights over specific details.
        6. Limit the total number of items in each list (keep it compact).

        ## Output Requirements
        - Output ONLY valid JSON
        - No explanation
        - No extra text
        """

        message = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}
        ]

        # 调用我们在 LangChainChat 中兼容实现的 gen 方法
        response = self.llm.gen(message)

        if response == "" or response == "None":
            return Knowledge

        try:
            parsed = json.loads(response)
            return parsed
        except Exception:
            # fallback
            return Knowledge