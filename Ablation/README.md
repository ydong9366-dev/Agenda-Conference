# 消融实验

## 调度消融：依赖就绪并发是否有效

该实验先生成一份冻结图计划，确保串行、分层并发和依赖就绪并发使用完全相同的题目、角色、分数和通信边。`dependency` 是当前实现：节点的所有前驱完成后立即启动；`layered` 等待当前层全部完成；`serial` 使用同一依赖顺序但一次只执行一个节点。

先生成计划（这一步只做角色选择和 VGAE 构图，不调用答题 LLM）：

```powershell
python -m Ablation.run_mmlupro_scheduling `
  --prepare-only `
  --plan result/ablation/mmlupro_scheduling_plan.json `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --load-model models/vgae/mmlupro/graph_policy_train350.pth `
  --split test `
  --subset-csv datasets/MMLU-Pro/test_210_15_per_category_seed42.csv `
  --memory-scope none `
  --optimized-spatial `
  --density-threshold 0.46 `
  --num-rounds 1 `
  --limit-questions 210 `
  --batch-size 1 `
  --llm-concurrency 4 `
  --llm-name deepseek-V3.2
```

再分别运行三种调度方式。每次使用不同的 `--output`，避免覆盖结果：

```powershell
python -m Ablation.run_mmlupro_scheduling --schedule serial --plan result/ablation/mmlupro_scheduling_plan.json --output result/ablation/mmlupro_scheduling_serial.json --selection-model-dir models/agent_selection/score_mlp_3way --capability-model models/agent_selection/capability_mmlupro.pkl --load-model models/vgae/mmlupro/graph_policy_train350.pth --split test --subset-csv datasets/MMLU-Pro/test_210_15_per_category_seed42.csv --memory-scope none --optimized-spatial --density-threshold 0.46 --num-rounds 1 --limit-questions 210 --batch-size 1 --llm-concurrency 1 --llm-name deepseek-V3.2

python -m Ablation.run_mmlupro_scheduling --schedule layered --plan result/ablation/mmlupro_scheduling_plan.json --output result/ablation/mmlupro_scheduling_layered.json --selection-model-dir models/agent_selection/score_mlp_3way --capability-model models/agent_selection/capability_mmlupro.pkl --load-model models/vgae/mmlupro/graph_policy_train350.pth --split test --subset-csv datasets/MMLU-Pro/test_210_15_per_category_seed42.csv --memory-scope none --optimized-spatial --density-threshold 0.46 --num-rounds 1 --limit-questions 210 --batch-size 1 --llm-concurrency 4 --llm-name deepseek-V3.2

python -m Ablation.run_mmlupro_scheduling --schedule dependency --plan result/ablation/mmlupro_scheduling_plan.json --output result/ablation/mmlupro_scheduling_dependency.json --selection-model-dir models/agent_selection/score_mlp_3way --capability-model models/agent_selection/capability_mmlupro.pkl --load-model models/vgae/mmlupro/graph_policy_train350.pth --split test --subset-csv datasets/MMLU-Pro/test_210_15_per_category_seed42.csv --memory-scope none --optimized-spatial --density-threshold 0.46 --num-rounds 1 --limit-questions 210 --batch-size 1 --llm-concurrency 4 --llm-name deepseek-V3.2
```

比较每个 JSON 的 `evaluation_elapsed_s`、`mean_task_s`、`p95_task_s`、`accuracy` 和 `tasks[*].node_timings`。先重复每种调度 3 次，再报告均值和标准差。`batch-size=1` 用于隔离“题目之间并发”，而角色节点仍允许按 `llm-concurrency=4` 并发。

已有冻结计划的阈值为 0.46；运行参数应与计划一致。可增加 `--validate-only` 先验证配置和题集，不调用答题模型。报错中的 settings 会显示各字段的（计划值，当前值）。

## A6：同边数随机 DAG

从原方案生成的实际 DAG 读取边数，再随机排列角色，从所有前向边中无放回抽取相同数量的边。角色及 MLP 分数保持不变，最终决策仍聚合所有角色。仅支持单轮空间通信和完整候选掩码；不保证所有合法 DAG 等概率。

以下命令对应原方案的原始阈值 0.47，不使用映射：

```powershell
python -m Ablation.run_mmlupro_random_dag `
  --ablation-seed 42 `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --load-model models/vgae/mmlupro/graph_policy_train350.pth `
  --split test `
  --subset-csv datasets/MMLU-Pro/test_210_15_per_category_seed42.csv `
  --memory-scope none `
  --optimized-spatial `
  --density-threshold 0.47 `
  --num-rounds 1 `
  --limit-questions 210 `
  --batch-size 4 `
  --llm-concurrency 4 `
  --llm-name deepseek-V3.2
```

若对应的主实验使用映射 `0.4 0.5` 和阈值 `0.5`，将上述阈值参数替换为 `--edge-score-range 0.4 0.5 --density-threshold 0.5`；不要混用两组基线。

重复实验修改 `--ablation-seed`。日志中 `[A6 RandomMatchedDAG]` 输出原边数和随机边数；逐题 trace 的 `extra` 保存 `ablation`、`ablation_seed`、`original_edge_roles`、`random_edge_roles` 和 `original_edge_count`。`executed_edges` 是实际随机图，概率矩阵仍来自替换前的 VGAE，不表示随机采样概率。

离线检查：`python -m unittest Ablation.test_random_dag`。

这里存放不改变主流程的消融入口。

## 同人数随机选人

该实验先用原选择器确定每道题的角色数量，再从同一候选池随机抽取相同数量的角色，后续使用相同的 VGAE、阈值、LLM 和评测题集。

```powershell
$env:ABLATION_SEED = "42"
python -m Ablation.run_mmlupro_random_matched `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --load-model models/vgae/mmlupro/graph_policy_train350.pth `
  --split test `
  --subset-csv datasets/MMLU-Pro/test_210_15_per_category_seed42.csv `
  --memory-scope none `
  --optimized-spatial `
  --density-threshold 0.5 `
  --limit-questions 210 `
  --batch-size 4 `
  --llm-concurrency 4 `
  --llm-name deepseek-V3.2
```

默认使用当时生成的 `datasets/MMLU-Pro/test_210_15_per_category_seed42.csv`；如果不写 `--subset-csv`，入口会自动补上这个文件。重复实验时只改 `ABLATION_SEED`，并保持题集和其余参数不变。该入口沿用原脚本的参数；目前随机消融固定使用中性余弦特征 `0.5` 为随机角色计算 MLP 特征。
