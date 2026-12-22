"""Run the MemoryArena data -> scores -> MLP/coverage -> VGAE workflow."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from ExperimentDy.memoryarena_data import ROOT, MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "prepare", "collect", "selection", "vgae"], default="all")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "result/memoryarena/run1")
    parser.add_argument("--env-url", default="http://127.0.0.1:8012")
    parser.add_argument("--mlp-epochs", type=int, default=80)
    parser.add_argument("--vgae-epochs", type=int, default=1)
    parser.add_argument("--memory-scope", choices=["none", "session"], default="session")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    selection = run / "selection"
    common = ["--manifest", str(args.manifest.resolve())]
    scores = ["--scores", str(run / "scores.jsonl"), "--output-dir", str(selection)]
    commands = {
        "prepare": ["ExperimentDy.memoryarena_data", *common],
        "collect": ["ExperimentDy.memoryarena_selection", "collect", *common, *scores],
        "selection": ["ExperimentDy.memoryarena_selection", "train", *common, *scores,
                      "--epochs", str(args.mlp_epochs)],
        "vgae": ["ExperimentDy.train_memoryarena_vgae", *common,
                 "--selection-model-dir", str(selection), "--env-url", args.env_url,
                 "--epochs", str(args.vgae_epochs), "--memory-scope", args.memory_scope,
                 "--save-model", str(run / "vgae.pth"), "--output", str(run / "train.jsonl")],
    }
    stages = list(commands) if args.stage == "all" else [args.stage]
    if not args.dry_run and args.stage == "all":
        from ExperimentDy.train_memoryarena_vgae import EnvironmentClient
        print(json.dumps(EnvironmentClient(args.env_url).health()))
    for stage in stages:
        command = [sys.executable, "-m", *commands[stage]]
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
