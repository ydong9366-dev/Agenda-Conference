# MemoryArena 完整训练流程

入口：`python -m ExperimentDy.memoryarena_pipeline`。
流程：固定划分 → 采集任务／角色适配度 → MLP → 能力覆盖模型 → VGAE。
涵盖购物、搜索、旅行、数学和物理五个子集。LLM 不参与梯度更新；训练参数是选择器 MLP 和通信图 VGAE。

## 数据协议

`datasets/MemoryArena/splits/agenda_seed42.json` 固定了 491／107／103 个训练／验证／测试任务组，
分别包含 3398／725／727 个会话。官方数据只有 test；这里是自定义实验划分，不能将训练后的全量结果当作官方测试成绩。
共享题目或论文标识的任务归入同一集合。数据改变、划分重叠或源内容跨集合重复时立即报错。

适配度为当前会话文本与角色的匹配分数，不是执行正确率。采集覆盖全部集合，但 MLP 仅在 train 更新，
validation 早停，test 在训练结束后报告；能力模型只拟合 train。
采集不传参考答案或未来会话，所有会话沿用同一份组级划分，不能用原有随机按单题划分的命令重新划分。

## 官方环境准备

已核对官方代码版本 `6cd9de14b71915e39ac742a20dc33785e14b6aab`。
从本仓库根目录运行以下命令，将官方仓库检出到同级目录。

```powershell
git clone https://github.com/ZexueHe/MemoryArena.git ../MemoryArena-official
git -C ../MemoryArena-official checkout 6cd9de14b71915e39ac742a20dc33785e14b6aab
```

按官方仓库的 `setup_web_shopping.md`、`setup_web_search_env.md`、`setup_travel.md`、
`setup_formal_reasoning.md` 在独立 Python 环境准备依赖和资源。训练用 Agenda 环境，
官方环境用独立进程，避免本项目 `datasets/` 遮蔽 Hugging Face 的同名包。
适配服务额外使用 FastAPI、Uvicorn、requests（官方环境已有相关依赖时不用重复安装）。

从 Agenda 仓库根目录运行命令，按需调整 `datasets/MemoryArena/official_env.example.json` 中的相对路径，
指向实际源码、旅行数据库、搜索 FAISS 索引／ID 映射／语料、购物商品目录和已启动的 WebShop 服务。
源码会做哈希验证；升级上游前须重新检查接口。服务身份（源码及配置哈希）进入训练检查点。

官方环境使用 `OPENAI_API_KEY`、`OPENAI_BASE_URL`；搜索嵌入模型须与索引匹配。
Agenda 继续沿用现有 LLM 配置；适配度采集沿用 `template.env` 中的 `DEEPSEEK_*` 配置和 `AgentSelection/model_config.py`。
示例配置不含密钥。

在官方环境终端执行（`python` 应是安装了官方依赖的解释器）：

```powershell
python -I ExperimentDy/memoryarena_official_server.py `
  --config datasets/MemoryArena/official_env.example.json --check

python -I ExperimentDy/memoryarena_official_server.py `
  --config datasets/MemoryArena/official_env.example.json --port 8012
```

服务只绑定本机。跨机器使用 SSH 端口转发。预检查会加载资源、检查购物服务，缺失时拒绝启动。

| 子集 | 官方工具和评分接口 | 训练奖励 |
| --- | --- | --- |
| 数学、物理 | `MathEnvironment.judge`（含当前问题） | yes/no 等价判定 |
| 旅行 | `ToolExecutor`、官方计划解析器、`check_person_full_pass` | 官方离线 PS 的单人完整通过 |
| 搜索 | `OpenAISearcher.search/get_document`、`evaluate_answer_with_judge` | `correct`，不用 confidence 代替正确率 |
| 购物 | 官方任务重建、单步任务、`WebShopEnvironment`、`compute_reward_for_step` | 官方连续商品奖励 |

本适配器让 Agenda 生成动作，复用官方工具／评分函数，不运行官方的单智能体 LLM。
数学、物理当前采用直接文本推理；购物按官方 single-step 模式逐件处理。
旅行基准给定的 base person 计划是可见背景。购物最终响应只公开真实购买记录，不公开目标商品／评分分解。
与部分官方示例不同，**不把标准答案、判题反馈或正确商品历史写进记忆**，用于验证 Agenda 自己生成的记忆。
因此这是有明确协议的训练适配，不声称复制所有官方排行榜设置或全部聚合指标。

## 一键运行

在项目根目录、Agenda 训练环境中执行：

```powershell
python -m ExperimentDy.memoryarena_pipeline --dry-run
python -m ExperimentDy.memoryarena_pipeline --run-dir result/memoryarena/run1
```

`all` 会先检查环境服务，再调用付费模型。默认采集 4850 × 8 = 38800 条适配度记录；
每个会话批量评价八个角色。默认 MLP 80 个 epoch；VGAE 1 个 epoch，
每个任务组采样两条完整轨迹，每会话最多 30 次环境动作，每次动作都会调用选中智能体和决策模型。
只写代码和本地测试不会触发这些付费调用。

### 100 组小训练集

`datasets/MemoryArena/splits/agenda_seed42_train100.json` 从原训练集按五个子集分层抽取了
100 个完整任务组（697 个会话），验证集和测试集保持不变。未选中的 391 个训练组明确记录为
`excluded_groups`；重复题目或同论文任务仍作为整体抽取。使用独立运行目录，避免与完整数据产生的评分和模型混用：

```powershell
python -m ExperimentDy.memoryarena_pipeline `
  --manifest datasets/MemoryArena/splits/agenda_seed42_train100.json `
  --run-dir result/memoryarena/train100
```

完整适配度采集量降为 `(697 + 725 + 727) × 8 = 17192` 条；MLP 和能力模型只用其中
训练集的 `697 × 8 = 5576` 条更新参数。

也可分阶段执行，保持同一个 `--run-dir`：

```powershell
python -m ExperimentDy.memoryarena_pipeline --stage prepare --run-dir result/memoryarena/run1
python -m ExperimentDy.memoryarena_pipeline --stage collect --run-dir result/memoryarena/run1
python -m ExperimentDy.memoryarena_pipeline --stage selection --run-dir result/memoryarena/run1
python -m ExperimentDy.memoryarena_pipeline --stage vgae --run-dir result/memoryarena/run1
```

采集支持断点续采，MLP 已存在时拒绝覆盖。分阶段采集／MLP 不依赖环境服务。
测试少量图训练时可直接运行：

```powershell
python -m ExperimentDy.train_memoryarena_vgae `
  --selection-model-dir result/memoryarena/run1/selection `
  --group-limit 1 --max-steps 3 `
  --save-model result/memoryarena/smoke/vgae.pth `
  --output result/memoryarena/smoke/train.jsonl
```

`--group-limit` 是所选划分的前 N 个完整组，仅用于冒烟测试；不会截断组内会话。
主训练路径不使用 group-limit。`--device` 控制选择器设备，沿用现有 Graph 的 CPU 图模型实现。

## 图策略、记忆及恢复

连接中断或请求超时时，客户端默认重试 20 次（每次间隔 5 秒，单次请求仍受
`--env-timeout` 限制）。需要重启窗口 B 加载支持请求 ID 去重的新服务；旧服务不会重发动作。
同一服务实例缓存最近 128 次请求的结果，响应丢失时重试不会重复执行购物动作。
HTTP 500 等业务错误不自动重试。窗口 B 重启后会话丢失，客户端停止并提示恢复。

训练命令加 `--resume` 可自动加载 `--save-model` 指向的检查点，并为已存在的日志选择新文件名。
没有检查点时从头开始；已完成组跳过，未完成组重跑。训练参数和环境配置仍须匹配，
窗口 A 重启导致环境 ID 改变时仍会触发配置不匹配。此功能不自动启动服务、不恢复评测进度，
也不会自动合并历次运行的指标。禁止多个进程同时操作同一个共享购物环境。

### 冻结已有选择器，只缩减 VGAE 训练集

使用 `train100/selection` 在 50 组上训练时，直接调用 VGAE 入口：

```powershell
python -m ExperimentDy.train_memoryarena_vgae `
  --manifest datasets/MemoryArena/splits/agenda_seed42_train50.json `
  --selection-manifest datasets/MemoryArena/splits/agenda_seed42_train100.json `
  --selection-model-dir result/memoryarena/train100/selection `
  --save-model result/memoryarena/train50/vgae.pth `
  --output result/memoryarena/train50/train.jsonl
```

`--selection-manifest` 必须与选择器保存的清单哈希一致；两份清单必须来自同一数据源，
VGAE 训练组必须是选择器训练组的子集，验证和测试组必须保持一致。评测和恢复训练时也需
传入相同的两份清单与选择器路径。不需要重新采集评分或训练 MLP；此设置应报告为
“选择器训练 100 组，VGAE 训练 50 组”。完整 pipeline 不支持这个跨清单组合，请使用上述入口。

### 复用已加载的购物模拟器

购物配置支持 `shopping.existing_env_id`。如需复用已有环境，首次配置及窗口 A 重启后，
须用 `/list_envs` 查询新 ID 并更新配置，然后重启窗口 B。启用后，适配器只连接该模拟器，
ID 不存在会报错，不自动调用耗时的 `/create`。每个任务创建新的客户端和随机会话，
重置购买记录与任务进度；关闭适配器会话不销毁上游模拟器。仅支持串行购物会话，
不要同时运行多个训练进程共享该 ID。商品和索引保持加载。

修改环境配置会改变检查点契约；旧配置下的检查点不能直接恢复到新配置。

每个组的各候选轨迹从相同空记忆和相同角色选择开始，每个会话内部执行工具循环。
动作来自当前图；新的动作只接收当前会话工具历史和显式结构化记忆。
每次会话结束，使用该候选自己产生的经验更新 IMemory／CMemory；不依据得分挑选记忆。
组间不读写持久记忆文件。模板图始终保持空状态，各候选互不影响。

回报 = 组内平均官方会话奖励 − 边成本权重 × 轨迹平均 DAG 密度。
损失使用其他候选平均回报作为基线，乘以整条轨迹的图采样 log-probability，再加 KL 正则。
这将后续会话奖励纳入前序图决策的训练信号，不是独立单题训练。

有效动作次数耗尽计零分；HTTP／LLM／判题异常则中断，不当作答错。
组全部候选完成后才反向更新并原子替换检查点。检查点含优化器、组游标、随机数状态、数据／模型／环境身份。
恢复需保留相同训练参数，传 `--load-model`，并选新的 trace 输出路径：

```powershell
python -m ExperimentDy.train_memoryarena_vgae `
  --selection-model-dir result/memoryarena/run1/selection `
  --load-model result/memoryarena/run1/vgae.pth `
  --save-model result/memoryarena/run1/vgae.pth `
  --output result/memoryarena/run1/train_resumed.jsonl
```

## 留出评测与记忆消融

```powershell
python -m ExperimentDy.train_memoryarena_vgae `
  --selection-model-dir result/memoryarena/run1/selection `
  --load-model result/memoryarena/run1/vgae.pth `
  --evaluate test --output result/memoryarena/run1/test_memory.jsonl

python -m ExperimentDy.train_memoryarena_vgae `
  --selection-model-dir result/memoryarena/run1/selection `
  --load-model result/memoryarena/run1/vgae.pth `
  --evaluate test --ablate-memory --output result/memoryarena/run1/test_no_memory.jsonl
```

消融保持同一检查点特征维度，关闭记忆读取和更新。两次使用相同任务组、种子、角色选择和最大动作数，
组内工具历史在两种设置中都保留。评测用固定阈值图且不更新参数。
JSONL 保存各组、各会话奖励、完成状态、工具轨迹和角色；同名 `.config.json` 保存运行条件。
如需从头训练无记忆架构，可用单独 run-dir 和 `--memory-scope none`，其特征维度与 session 检查点不同。

## 本地验证状态

已执行数据完整性验证、CLI 检查、离线单元／集成测试，包括真实 VGAE 的梯度更新（模型与环境调用模拟）。
尚未执行付费采集或真实环境全流程训练。
当前示例路径缺：航班 CSV、搜索索引／ID 映射／语料、购物商品目录，且尚未确认 WebShop 服务可用。
请先完成上述官方环境资源准备；预检查会列出具体缺失路径。

```powershell
python -m unittest tests.test_memoryarena_training tests.test_memoryarena_agent_pool tests.test_memoryarena_dataset tests.test_dataset_memory_paths
```
