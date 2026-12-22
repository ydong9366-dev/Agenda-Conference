GSM8K 上游任务暴露对照数据

01_mlp_original 保存当前 MLP 的完整有效评分语料，以及固定训练、验证和测试分区。
all.jsonl 共 7,420 条记录、1,016 道任务。
train.jsonl 为 5,202 条、712 道任务。
validation.jsonl 为 1,109 条、152 道任务。
test.jsonl 为 1,109 条、152 道任务。

02_gsm8k_topology_train/train.jsonl 保存当前拓扑 checkpoint 对应的 300 道训练题。
已核对 checkpoint 中的数据集身份，包括题目顺序和题目答案摘要。

03_gsm8k_topology_test/test.jsonl 保存当前评测文件对应的 500 道测试题。
题目顺序及标准答案与 result/eval_dataset_gsm8k_agent_selection.json 一致。

04_mlp_without_gsm8k_test_overlap 是排除重叠并补足数据量后的对照数据集。
先移除与上述 500 道测试题重叠的 176 道题及其 704 条评分记录，
再使用 176 道无重叠的 GSM8K 题目生成同等数量的新评分。
train.jsonl 补充 116 道题、464 条记录，恢复为 5,202 条、712 道任务。
validation.jsonl 补充 30 道题、120 条记录，恢复为 1,109 条、152 道任务。
test.jsonl 补充 30 道题、120 条记录，恢复为 1,109 条、152 道任务。
all.jsonl 共 7,420 条记录、1,016 道任务。
补充评分沿用 deepseek-v4-pro、四个 GSM8K 智能体和 0.5 的 LLM 融合权重。
补齐后的 GSM8K 题目与当前拓扑训练 300 题及测试 500 题均无重叠。
补全前的数据保存在 04_mlp_without_gsm8k_test_overlap/filtered_before_replenishment。

MLP 分区由现有代码按种子 42、验证比例 0.15、测试比例 0.15 重建。
分区数量与已保存训练摘要一致。原 checkpoint 未保存逐题分区清单。
记录内的 split 字段表示采集来源标签，实际 MLP 分区以 train/validation/test 文件为准。

后续训练应读取三个固定分区，并传入 train_model 的 predefined_rows 参数。
直接使用常规 CLI 的 --input 会再次随机划分，无法维持本次固定分区。
新旧 MLP 的数据规模及分区任务数一致，可以在各自测试分区报告拟合指标；
用于判断上游暴露影响时，还应在同一批 GSM8K 拓扑训练题和测试题上比较预测。

manifest.json 保存来源文件摘要、移除及补充题目摘要和核验结果。
replenishment/score_responses_canonical.jsonl 保存与最终 704 条评分对应的 176 条模型响应。
原始响应日志因中断后的并发续跑包含重复请求，予以保留供审计，不作为训练数据。
本次交付为数据集，模型训练尚未执行。
