# MemoryArena

官方数据：[ZexueHe/memoryarena](https://huggingface.co/datasets/ZexueHe/memoryarena)。
官方环境：[ZexueHe/MemoryArena](https://github.com/ZexueHe/MemoryArena)。
接口核对版本：`6cd9de14b71915e39ac742a20dc33785e14b6aab`（环境仓库）。

这是包含形式推理（数学、物理）、旅行规划、网页搜索和购物的多会话记忆基准。
提供下载入口、原始任务组加载器，以及 Agenda 训练和官方工具／评分适配代码。
完整流程见 [MEMORYARENA_TRAINING.md](../../ExperimentDy/MEMORYARENA_TRAINING.md)；真实运行需要先准备官方环境资源。

## 下载

```powershell
python datasets/MemoryArena/download.py
```

依赖 `huggingface_hub`，数据保存在本目录的 `raw/`，可用 `--revision` 指定
数据仓库提交版本。脚本只下载，不运行上游代码或调用模型。
本地数据已下载并通过读取验证，数据版本：
`da1a37c8b19280e18627ca01cf368195a5e1d92e`。
五个 JSONL 文件均与下载元数据中的文件哈希一致；各子集组 ID 唯一，
问题与答案数量一致，加载后原始记录及会话顺序保持不变。

| 子集 | 任务组数 |
| --- | ---: |
| bundled_shopping | 150 |
| progressive_search | 221 |
| group_travel_planner | 270 |
| formal_reasoning_math | 40 |
| formal_reasoning_phys | 20 |

数学、物理子集分别有 354、86 个会话，均已通过 `reasoning_sessions` 遍历验证。

## 加载

```python
from datasets.memoryarena_dataset import MemoryArenaDataset

# 在项目根目录运行；支持 parquet、JSON 数组和 JSONL。
dataset = MemoryArenaDataset("datasets/MemoryArena/raw/formal_reasoning_math/data.jsonl")
group = dataset[0]  # 保留整个任务组及其原始字段和顺序

# 仅适用于 formal_reasoning_math / formal_reasoning_phys：
for session in dataset.reasoning_sessions(group):
    question = session["question"]
    background = session["background"]
    target = session["reference_answer"]  # 只供评分，不注入模型输入或记忆
```

Parquet 读取依赖 `pyarrow`。形式推理字段依据官方 `run_math.py`：
`id`、`paper_name`、`questions`、`answers`、`backgrounds`。
其他子集保留原始字段，需要按官方交互环境解释。

验证记忆作用时，应按组隔离记忆、组内按原顺序执行会话，在相同任务组上
比较启用/禁用记忆。不能将会话随机打乱或用普通字符串匹配替代官方评分。
本次未执行记忆有效性实验。

## 智能体池

`PrePrune/prompt/memoryarena_prompt_set.py` 沿用现有数据集的角色标签、
角色提示词、协作关系、结构化记忆模板和最终决策提示词接口。

| ID | 角色 | 职责 |
| --- | --- | --- |
| memoryarena_0 | Task Dependency Analyst | 拆解任务和跨会话依赖，跟踪约束更新 |
| memoryarena_1 | Memory Analyst | 从已提供的历史中筛选相关事实，核对来源与适用范围 |
| memoryarena_2 | Mathematical Reasoner | 数学推导、定义和前序结论的使用条件 |
| memoryarena_3 | Physical Reasoner | 物理规律、量纲和边界条件 |
| memoryarena_4 | Travel Planner | 多人行程、预算和共同活动约束 |
| memoryarena_5 | Search Analyst | 渐进搜索、实体关联和证据核对 |
| memoryarena_6 | Shopping Planner | 商品属性、组合兼容性和预算约束 |
| memoryarena_7 | Inspector | 审查结果、依赖一致性和缺失证据 |

```python
from AgentSelection.dataset_config import build_agent_specs

prompt_set, agents = build_agent_specs("memoryarena")
# 同样接受 MemoryArena、memory-arena、memory_arena。
# 通过现有选择器挑选角色后，以 domain="memoryarena" 创建 AnalyzeAgent。
```

这是供五个子集共用的候选池，不要求每次调用全部角色。每个角色默认数量为 1，
没有强制关键角色；未提供历史分数时使用现有中性分数 0.5。
Memory Analyst 只分析输入中实际提供的记忆，不自动读取全部历史或调用检索工具。
记忆模板的任务组与会话字段仅提供存储结构，运行器仍须负责组间隔离和组内顺序。
训练入口和官方工具／评分适配见上述训练文档；当前尚未生成真实训练后的能力模型。
