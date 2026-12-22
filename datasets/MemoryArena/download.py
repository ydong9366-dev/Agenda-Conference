"""Download the official dataset without importing the shadowed HF datasets package."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    destination = Path(__file__).resolve().parent / "raw"
    snapshot_download(
        repo_id="ZexueHe/memoryarena", repo_type="dataset",
        revision=args.revision, local_dir=str(destination),
    )
    print(f"MemoryArena downloaded to {destination}")


if __name__ == "__main__":
    main()
