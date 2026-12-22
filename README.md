# Agenda

**Accepted at AAMAS** · arXiv preprint in preparation

**Adaptive agent selection and learned communication graphs for language models**

[Method](#method) · [Setup](#setup) · [MMLU-Pro protocol](#mmlu-pro-protocol) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

This repository contains the conference implementation of Agenda. For each question, Agenda selects a team of language model agents, predicts which agents should exchange messages, and aggregates their answers. The team and communication graph can change from one question to the next.

The walkthrough uses **MMLU-Pro**, **Qwen Plus** (`qwen-plus`), one communication round, and no memory. It includes a comparison that keeps the selected team and final aggregation fixed while disabling communication.

> **Release scope.** The repository includes source code, tests, and split manifests. You will need to obtain the datasets and embedding model, configure API access, and supply or train model weights. The original pretrained checkpoints are unavailable in this release. The full workflow has yet to be verified in a clean environment.

## Method

1. **Select agents.** A multilayer perceptron scores how well each agent fits the question. The selector combines these scores with capability coverage. In the example below, it selects up to three agents.
2. **Learn a communication graph.** An attention encoder and a variational graph autoencoder (VGAE) predict directed edges between agents. During training, Agenda samples multiple graphs for the same question and compares their rewards.
3. **Run inference.** Agenda uses the posterior mean and a fixed edge threshold to construct a directed acyclic graph. Agents pass messages along its edges, and a final agent combines their responses. Graph selection at inference requires neither reference answers nor a separate reward model.

Optional memory modules store individual experience (IMemory) and collaboration history (CMemory). See the [graph policy training notes](ExperimentDy/GRAPH_POLICY_TRAINING.md) for implementation details.

| Directory | Contents |
| --- | --- |
| [AgentSelection](AgentSelection/) | Compatibility scoring, capability estimation, and team selection |
| [PrePrune](PrePrune/) | Agent roles, model clients, graph execution, and memory |
| [ExperimentDy](ExperimentDy/) | Training, evaluation, split generation, and diagnostics |
| [Ablation](Ablation/) | Controlled comparisons and scheduling experiments |
| [datasets](datasets/) | Data loaders and split manifests |
| [tests](tests/) | Unit tests |

Additional experiment guides cover [GSM8K](ExperimentDy/GSM8K_TRAINING.md), [HumanEval](ExperimentDy/HUMANEVAL_TRAINING.md), and [MemoryArena](ExperimentDy/MEMORYARENA_TRAINING.md). Some supporting documents are in Chinese.

## Setup

Run the commands from the repository root. The examples use PowerShell on Windows with Python 3.11.

```powershell
git clone https://github.com/ydong9366-dev/Agenda-Conference.git
cd Agenda-Conference
```

### Environment

The following versions come from the reference environment. For GPU support, choose a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your driver. The legacy `requirements.txt` covers other experiments and may conflict with these versions.

```powershell
conda create -n agenda python=3.11 -y
conda activate agenda
python -m pip install torch==2.11.0
python -m pip install numpy==1.26.4 pandas==3.0.1 scipy==1.17.1 scikit-learn==1.8.0 pyarrow==23.0.1
python -m pip install sentence-transformers==2.6.0 transformers==4.38.0 huggingface-hub==0.36.2
python -m pip install openai==2.29.0 httpx==0.28.1 python-dotenv==1.2.2 class-registry==2.1.2 "setuptools<81"
python -m pip install langchain-openai==1.2.2 langchain-google-genai==4.2.4 langchain-core==1.4.1
python -m pip install tenacity==9.1.4 tiktoken==0.12.0 loguru==0.7.3 wikipedia==1.4.0 astunparse==1.6.3 shortuuid==1.0.13 requests==2.32.5 tqdm filelock
python -m pip check
```

The registry depends on `pkg_resources`, which is why the setup pins `setuptools<81`. Save the resolved dependencies with `python -m pip freeze` when reporting results.

### Embeddings

Download [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) before importing the experiment modules.

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', local_dir='models/all-MiniLM-L6-v2')"
```

Run all commands from the repository root. To use a different model directory, set `AGENDA_EMBEDDING_MODEL` before starting Python and pass the same directory to `--embedding-model` during selector training. The preprocessor stores the path. Check that the embedding backend used MiniLM rather than the TF-IDF fallback.

### API access

Score collection, training, and evaluation can incur API charges. Set credentials in your local session and keep [template.env](template.env) free of secrets. Choose the endpoint for your account region.

```powershell
$env:QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:QWEN_API_KEY = "YOUR_API_KEY"
$env:AGENDA_TRACE_TOPOLOGY = "1"
```

The selector uses a separate scoring model. Before collecting scores, check `BASE_MODEL` in [model_config.py](AgentSelection/model_config.py) and set `DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY` for that provider. The experiment flag `--llm-name` controls the answering model independently.

## MMLU-Pro protocol

Agenda partitions the official MMLU-Pro **test** set into three disjoint subsets across 14 categories. The official **validation** set remains separate for development and selector training. Report scores under this custom protocol separately from full official benchmark scores.

| Custom split | Per category | Total | Purpose |
| --- | ---: | ---: | --- |
| Train | 25 | 350 | Learn the graph policy |
| Validation | 10 | 140 | Select the checkpoint and edge threshold |
| Test | 100 | 1,400 | Evaluate the frozen configuration |

### Prepare the data

Obtain the official splits from [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) under the dataset terms. The following script creates `datasets/MMLU-Pro/test.csv` and `validation.csv` and preserves any existing files.

```powershell
@'
from pathlib import Path
import pandas as pd
from huggingface_hub import snapshot_download

root = Path("datasets/MMLU-Pro")
targets = [root / f"{split}.csv" for split in ("test", "validation")]
if any(path.exists() for path in targets):
    raise FileExistsError("Preserve existing CSV files and their split manifest")
snapshot = Path(snapshot_download(
    "TIGER-Lab/MMLU-Pro", repo_type="dataset", allow_patterns=["data/*.parquet"]
))
print("Dataset snapshot:", snapshot.name)
root.mkdir(parents=True, exist_ok=True)
for split, target in zip(("test", "validation"), targets):
    shards = sorted((snapshot / "data").glob(f"{split}-*.parquet"))
    frame = pd.concat([pd.read_parquet(path) for path in shards], ignore_index=True)
    frame["options"] = frame["options"].map(lambda values: repr(list(values)))
    frame.to_csv(target, index=False)
'@ | python -
```

Keep the dataset revision and the CSV columns `question_id, question, options, answer, answer_index, cot_content, category, src`.

**Using the released split.** Keep the [included manifest](datasets/MMLU-Pro/splits/agenda_25_per_category.json). Verify the input before making paid calls.

```powershell
python -c "from ExperimentDy.mmlupro_splits import load_split; print(len(load_split('train')))"
```

The expected training size is 350. If validation fails, check the dataset revision, row order, and option serialization. The loader checks a digest of the parsed records. A fresh download may differ from the original data.

**Starting a new experiment.** To use a different snapshot, create a separate manifest and pass its path with `--split-manifest` to every training and evaluation command.

```powershell
python -m ExperimentDy.mmlupro_splits --output datasets/MMLU-Pro/splits/new_run.json
```

The generator uses seed 42 and excludes questions found in local traces. The seed alone cannot reconstruct the released split. Train new checkpoints for a new manifest.

### Local checks

With the released manifest and matching CSV in place, first export the 210-question subset required by the split test. These tests exercise the graph policy, split logic, and data loader without paid model calls.

```powershell
python -m ExperimentDy.prepare_mmlupro_test210
python -m unittest discover -s tests -p test_graph_policy_training.py
python -m unittest discover -s tests -p test_mmlupro_splits.py
python -m unittest discover -s tests -p test_mmlupro_dataset.py
```

## Training

### 1. Prepare the selector

Skip this step if you already have compatible, trusted copies of all three files.

- `models/agent_selection/score_mlp_3way/model.pt`
- `models/agent_selection/score_mlp_3way/preprocessor.pkl`
- `models/agent_selection/capability_mmlupro.pkl`

The commands below train a new selector using only the 70 official MMLU-Pro validation questions. The original selector used multiple datasets, so this procedure can produce different agent assignments and scores.

```powershell
python -m AgentSelection.collect_scores --datasets mmlupro --output result/agent_selection/compatibility_scores.jsonl

python -m AgentSelection.score_mlp.train `
  --input result/agent_selection/compatibility_scores.jsonl `
  --output-dir models/agent_selection/score_mlp_3way `
  --embedding-model models/all-MiniLM-L6-v2 --epochs 80 --device cpu

python -m AgentSelection.fit_capability `
  --dataset mmlupro `
  --input result/agent_selection/compatibility_scores.jsonl `
  --output models/agent_selection/capability_mmlupro.pkl --max-clusters 8
```

The MLP learns compatibility scores. Its training, validation, and test partitions group examples by task in a 70/15/15 ratio. Inspect the embedding backend, validation error, and ranking metrics in `training_summary.json`.

### 2. Run a small training job

Start with 20 questions in five batches. Each multi-agent question receives two sampled graphs. Single-agent questions run once.

```powershell
python -m ExperimentDy.train_mmlupro_vgae `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --f2-weight 0.5 --selection-min-gain 0.03 `
  --load-model= --save-model models/vgae/mmlupro/graph_policy_smoke20.pth `
  --train-limit 20 --num-iterations 5 --batch-size 4 `
  --graph-samples 2 --max-agents 3 --num-rounds 1 `
  --llm-name qwen-plus --llm-temperature 0 --lr 0.0001 `
  --training-edge-epsilon 0 --training-edge-epsilon-final 0 `
  --kl-loss-weight 0.00002 --sparsity-loss-weight 0 `
  --edge-cost-weight 0.01 --memory-scope none
```

The reward is **answer correctness − 0.01 × DAG edge density**. For each graph, the policy uses the mean reward of the other graphs for the same question as a baseline. Equal rewards yield no policy gradient. The training objective also includes KL regularization.

Check for failed tasks, non-finite losses, and differences in correctness across graphs. Inspect `accuracy_contrast_groups`, `tie_groups`, and `mean_distinct_graphs`. Training accuracy averages valid candidate executions. It does not measure held-out performance.

### 3. Check the communication baseline

Run both commands in one PowerShell session on the same 20 validation questions. The `Debate` control lets agents answer independently and retains the final aggregation step.

```powershell
$EvalArgs = @(
  '--selection-model-dir', 'models/agent_selection/score_mlp_3way',
  '--capability-model', 'models/agent_selection/capability_mmlupro.pkl',
  '--f2-weight', '0.5', '--selection-min-gain', '0.03',
  '--load-model', 'models/vgae/mmlupro/graph_policy_smoke20.pth',
  '--max-agents', '3', '--split', 'validation', '--limit-questions', '20',
  '--batch-size', '1', '--num-rounds', '1',
  '--llm-name', 'qwen-plus', '--memory-scope', 'none'
)

# Learned topology: posterior-mean probabilities, fixed threshold, DAG checks.
python -m ExperimentDy.run_mmlupro_agent_selection @EvalArgs --optimized-spatial --density-threshold 0.5

# Same selected agents, no inter-agent communication, with final aggregation.
python -m ExperimentDy.run_mmlupro_agent_selection @EvalArgs --mode Debate
```

Compare per-question answers, executed edges, failures, token usage, and cost. Use this small run to check that the pipeline works.

### 4. Train on the full split

Start a fresh checkpoint for 350 questions. The 88 batches include a final batch of two. Each graph execution may require several model calls.

```powershell
python -m ExperimentDy.train_mmlupro_vgae `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --f2-weight 0.5 --selection-min-gain 0.03 `
  --load-model= --save-model models/vgae/mmlupro/graph_policy_train350.pth `
  --train-limit 350 --num-iterations 88 --batch-size 4 `
  --graph-samples 2 --max-agents 3 --num-rounds 1 `
  --llm-name qwen-plus --llm-temperature 0 --lr 0.0001 `
  --training-edge-epsilon 0 --training-edge-epsilon-final 0 `
  --kl-loss-weight 0.00002 --sparsity-loss-weight 0 `
  --edge-cost-weight 0.01 --memory-scope none
```

To resume an interrupted run, replace `--load-model=` with `--load-model models/vgae/mmlupro/graph_policy_train350.pth`. Keep the same data order, selector, model, features, and objective. The iteration count specifies the total target. The 20-question checkpoint belongs to a different training set.

## Evaluation

Repeat the validation comparison with `graph_policy_train350.pth` and all 140 validation questions. Freeze the checkpoint and threshold before evaluating the test set. The example assumes a threshold of 0.5.

```powershell
python -m ExperimentDy.run_mmlupro_agent_selection `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_mmlupro.pkl `
  --f2-weight 0.5 --selection-min-gain 0.03 `
  --load-model models/vgae/mmlupro/graph_policy_train350.pth `
  --optimized-spatial --density-threshold 0.5 --max-agents 3 `
  --split test --limit-questions 1400 --batch-size 1 --num-rounds 1 `
  --llm-name qwen-plus --memory-scope none
```

For the corresponding control, replace `--optimized-spatial --density-threshold 0.5` with `--mode Debate`. When evaluating in segments, use `--skip-questions` and `--limit-questions`. Divide the total number of correct answers by the total number of questions across segments.

### Outputs and reproducibility

| Output | Location | What to preserve |
| --- | --- | --- |
| Run logs | `ExperimentDy/logs/` | Failures, model settings, and token usage |
| Graph traces | `result/topology_traces/YYYYMMDD.jsonl` | Run times and phases, since several runs can share one file |
| Evaluation questions | `result/eval_dataset_mmlupro_agent_selection.json` | Copy after each run because later runs overwrite it |
| Model weights | Path passed to `--save-model` | Checkpoint, selector, and preprocessing files |

Record the commit, commands, package versions, dataset and checkpoint hashes, embedding revision, provider model version, and per-question outputs. Hosted models can vary even at temperature zero. For memory experiments, also record the initial memory state, update policy, question order, and batch size. Match the checkpoint to the memory mode and feature dimensions.

## Citation

To cite the implementation, use the entry below and record the commit returned by `git rev-parse HEAD` for your experiment.

```bibtex
@misc{agenda_conference_software,
  title = {{Agenda}: Conference Implementation},
  howpublished = {GitHub repository},
  url = {https://github.com/ydong9366-dev/Agenda-Conference}
}
```

## Acknowledgments

Agenda draws on [GPTSwarm](https://github.com/metauto-ai/GPTSwarm). We thank the teams behind [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) and [Sentence Transformers](https://www.sbert.net/) for the benchmark and embedding model.
