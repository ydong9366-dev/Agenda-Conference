"""Filter legacy MemoryArena scores into a new manifest and agent pool."""

import argparse
import json
from pathlib import Path

from AgentSelection.dataset_config import build_agent_specs
from ExperimentDy.memoryarena_data import load_manifest, score_tasks


def filter_scores(source, output, manifest, agent_dataset):
    manifest_data, groups = load_manifest(manifest)
    expected = {task.task_id: task for task in score_tasks(manifest_data, groups)}
    _, agents = build_agent_specs(agent_dataset)
    by_name = {agent.name: agent for agent in agents}
    latest = {}
    with Path(source).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            task = expected.get(row.get("task_id"))
            agent = by_name.get(row.get("agent_name"))
            if task is None or row.get("dataset") != "memoryarena" or agent is None:
                continue
            if row.get("task_text") != task.prompt or row.get("agent_description") != agent.description:
                raise ValueError(f"Legacy score metadata mismatch at line {line_number}: {row.get('task_id')}")
            updated = dict(row)
            updated["split"] = task.split
            updated["agent_id"] = agent.agent_id
            updated["agent_name"] = agent.name
            updated["agent_description"] = agent.description
            latest[(task.task_id, agent.agent_id)] = updated
    rows = sorted(latest.values(), key=lambda row: (row["task_id"], row["agent_id"]))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Selected {len(rows)} rows for {len(expected)} tasks and {len(agents)} agents")
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--agent-dataset", default="memoryarena_mathphys",
                        choices=["memoryarena", "memoryarena_mathphys"])
    args = parser.parse_args()
    filter_scores(args.source, args.output, args.manifest, args.agent_dataset)


if __name__ == "__main__":
    main()
