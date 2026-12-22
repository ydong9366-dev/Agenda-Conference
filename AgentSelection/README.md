# AgentSelection

## 采集任务-智能体适配度数据

如果只需要为 MLP 获取“任务描述 + 智能体描述 + 评分”数据，不需要调用智能体生成答案，运行：

```powershell
python -m AgentSelection.collect_scores `
  --output result/agent_selection/compatibility_scores.jsonl
```

默认采集：MMLU dev 285 个任务、MMLU-Pro validation 每个学科 5 个任务、GSM8K train 500 个任务和 HumanEval 161 个任务。每个任务会与该数据集自己的智能体池组合，预计生成 7420 条任务-智能体记录，包含连续的 `cosine_score`、`llm_score`、`hybrid_score`，以及用于分析的 `llm_score_quantized`。

程序按“数据集 + split + 任务 ID + 智能体 ID”断点续采。中断后重复运行相同命令即可继续；如果需要重新请求已有记录，增加 `--no-resume`。

该目录负责采集“任务—智能体”行为数据，为后续成功概率预测和智能体选择提供数据。

采集使用的基座模型在 `AgentSelection/model_config.py` 中硬编码。切换模型时只需修改
`BASE_MODEL`；API Key 和 Base URL 仍从项目根目录的 `template.env` 读取。

## 输出内容

每个 JSONL 记录对应一个任务和一个智能体，包含：

- 任务文本与参考答案；
- MMLU-Pro 的任务学科 `task_category`；
- 智能体名称、描述、任务—智能体匹配得分和历史先验得分；
- 原始回答、标准化回答和 `agent_correct`；
- 请求状态、耗时、Token 使用量和错误信息。

## 使用方法

程序会自动读取项目根目录的 `template.env`，使用其中的 `DEEPSEEK_API_KEY` 和
`DEEPSEEK_BASE_URL`。也可以通过环境变量或命令行参数覆盖：

```powershell
$env:DEEPSEEK_API_KEY = "your-api-key"
$env:DEEPSEEK_BASE_URL = "https://your-endpoint/v1"
```

采集 MMLU 原始 CSV：

```powershell
python -m AgentSelection.collect_data `
  --input datasets/MMLU/data/dev `
  --dataset mmlu `
  --split dev `
  --limit 100 `
  --output result/agent_selection/mmlu_dev.jsonl
```

程序按“数据集 + split + 任务 ID + 智能体 ID”断点续采，重复执行不会重复请求。`--no-resume` 可关闭该行为。
单次 API 请求默认最多等待 180 秒，可通过 `--api-timeout` 调整；失败请求不会被标记为已完成，重新运行相同命令即可重试。

候选智能体池由数据集对应的 `PromptSet` 自动生成。采集每个任务时，程序调用
`TaskAgentScorer` 计算混合匹配分数：将任务和智能体描述的余弦相似度映射到
`[0, 1]`，再与连续的大模型评分按 `0.5/0.5` 加权，并将结果写入 `agent_score`。
如果大模型评分超时或解析失败，则该任务回退为仅使用余弦相似度，避免将
API 故障误当作评分 `0.0`。回答请求和评分请求都使用命令行指定的模型、API Key 和 Base URL。

如需同时计算历史先验分数，可通过已有 JSONL 计算平滑历史正确率。该分数写入
`agent_prior_score`，不会覆盖当前任务的 `agent_score`：

```powershell
python -m AgentSelection.collect_data `
  --input datasets/MMLU/data/dev `
  --dataset mmlu `
  --split dev `
  --output result/agent_selection/mmlu_val.jsonl `
  --prior-data result/agent_selection/mmlu_train.jsonl
```

`--prior-data` 只使用请求成功且已完成评测的记录，避免把 API 失败当作答错。

当前内置了 MMLU/MMLU-Pro 选项题、GSM8K 数值题和 HumanEval 代码执行评估。HumanEval 会提取模型代码，在隔离 Python 进程中运行每个任务自带的官方测试；代码执行默认超时 5 秒。

采集 HumanEval：

```powershell
python -m AgentSelection.collect_data `
  --input datasets/humaneval/humaneval-py.jsonl `
  --dataset humaneval `
  --split test `
  --limit 20 `
  --output result/agent_selection/humaneval_test.jsonl
```

MMLU-Pro 建议按学科分层采样。`--per-category 10` 表示每个学科最多采集 10 个任务：

```powershell
python -m AgentSelection.collect_data `
  --input datasets/MMLU-Pro/validation.csv `
  --dataset mmlu-pro `
  --split validation `
  --per-category 10 `
  --output result/agent_selection/mmlupro_validation.jsonl
```

`--limit` 和 `--per-category` 不能同时使用；前者是全局随机采样，后者是按学科分层采样。

## 训练成功概率 MLP

## 训练适配度 MLP

`score_mlp` 用连续 `hybrid_score` 训练回归模型，不使用 `agent_correct`。输入包含任务/智能体文本向量、交互特征、差异特征和 `cosine_score`；`llm_score` 和 `hybrid_score` 只作为离线训练目标相关信息，其中 `hybrid_score` 不进入输入，避免标签泄漏。

使用已采集的四个数据集训练：

```powershell
python -m AgentSelection.score_mlp.train `
  --input result/agent_selection/compatibility_scores_raw.jsonl `
  --output-dir models/agent_selection/score_mlp_all `
  --epochs 80 `
  --device cpu
```

训练目录会保存 `model.pt`、`preprocessor.pkl` 和 `training_summary.json`。数据按完整任务划分为训练集、验证集和独立测试集，默认比例为 `70%/15%/15%`，避免同一任务泄漏到不同集合。测试集只在训练结束后评估。预测新任务时，智能体 JSON 至少应包含 `agent_id`、`agent_name`、`agent_description` 和 `cosine_score`：

```powershell
python -m AgentSelection.score_mlp.predict `
  --model-dir models/agent_selection/score_mlp_all `
  --task-text "your task text" `
  --agents-json agents.json `
  --device cpu
```

## 使用 MLP 进行边际贡献选择

先使用已有任务-智能体评分记录，为每个数据集拟合任务需求画像的能力覆盖模型。每个任务由其对全部智能体的适配度向量表示，`M` 在候选范围内通过轮廓系数自动选择；完成敏感性测试后可用 `--n-clusters` 固定最终的 `M`：

```powershell
python -m AgentSelection.fit_capability `
  --dataset mmlupro `
  --input result/agent_selection/compatibility_scores_raw.jsonl `
  --output models/agent_selection/capability_mmlupro.pkl `
  --max-clusters 8
```

MMLU、GSM8K 和 HumanEval 只需将 `--dataset` 改为对应名称，并分别保存模型文件。

选择器在运行时只使用文本向量和 MLP，不再调用评分 LLM。智能体 JSON 需要包含 `agent_id`、`agent_name` 和 `agent_description`，可选 `cost`：

```powershell
python -m AgentSelection.selector `
  --model-dir models/agent_selection/score_mlp_3way `
  --task-text "your task text" `
  --agents-json agents.json `
  --max-agents 3 `
  --device cpu
```

启用 `F2` 时增加：

```powershell
python -m AgentSelection.selector `
  --model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --task-text "your task text" `
  --agents-json agents.json `
  --max-agents 3 `
  --f2-weight 0.3 `
  --device cpu
```

在验证集上比较不同能力维度数 `M`：

```powershell
python -m AgentSelection.evaluate_f2 `
  --input result/agent_selection/compatibility_scores_raw.jsonl `
  --model-dir models/agent_selection/score_mlp_3way `
  --output result/agent_selection/f2_m_sensitivity.json `
  --max-agents 3 `
  --f2-weight 0.3 `
  --max-clusters 8 `
  --evaluation-split validation `
  --device cpu
```

确定 `M` 后，只在最终实验中将 `--evaluation-split` 改为 `test`，不要依据测试集结果再次调整 `M`。

选择目标是封顶的累计适配度 `U(S)=min(1, sum(score_i))`，其中 `score_i` 是 MLP 预测的任务—智能体兼容度分数，不表示任务成功概率。每轮选择兼容度边际收益/成本最大的智能体；`--budget`、`--min-gain` 和 `--target-utility` 可分别限制预算、最小新增收益和目标适配度。

清洗采集结果后，使用任务级划分训练 MLP：

```powershell
python -m AgentSelection.mlp.train `
  --input result/agent_selection/mmlupro_validation_hybrid_clean.jsonl `
  --output-dir models/agent_selection/mlp_mmlupro `
  --epochs 80 `
  --device cpu
```

模型目录会保存 `model.pt`、`preprocessor.pkl` 和 `training_summary.json`。输入特征为
任务向量、智能体描述向量、逐元素乘积、绝对差异和 `agent_score`，总维度为 1537；标签为
`agent_correct`。预测时调用 `AgentSelection.mlp.predict.MLPPredictor`，并为每个候选智能体
传入当前任务对应的 `agent_score`。

对比固定概率、`agent_score` 和 MLP：

```powershell
python -m AgentSelection.mlp.compare `
  --input result/agent_selection/mmlupro_validation_hybrid_clean.jsonl `
  --model-dir models/agent_selection/mlp_mmlupro `
  --device cpu
```

该脚本在相同的任务级验证集上报告分类指标以及 Top-1、Top-3、Top-5 选择命中率。
