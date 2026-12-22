"""Export 15 questions per category from the existing custom test split."""

import csv
import json
import random
from collections import Counter
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "datasets/MMLU-Pro"
    manifest = json.loads(
        (root / "splits/agenda_25_per_category.json").read_text(encoding="utf-8")
    )
    test_ids = set(manifest["splits"]["test"])
    excluded = set(manifest["splits"]["train"]) | set(manifest["splits"]["validation"])
    with (root / "test.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        rows = [row for row in reader if int(row["question_id"]) in test_ids]
    assert len(rows) == len(test_ids) == 1400
    assert len({row["question_id"] for row in rows}) == len(rows)
    categories = sorted({row["category"] for row in rows})
    assert len(categories) == 14
    rng = random.Random(42)
    selected = []
    for category in categories:
        candidates = sorted(
            (row for row in rows if row["category"] == category),
            key=lambda row: int(row["question_id"]),
        )
        selected.extend(rng.sample(candidates, 15))
    rng.shuffle(selected)
    ids = {int(row["question_id"]) for row in selected}
    assert len(selected) == len(ids) == 210
    assert ids <= test_ids and not ids & excluded
    assert set(Counter(row["category"] for row in selected).values()) == {15}
    output = root / "test_210_15_per_category_seed42.csv"
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as file:
            assert list(csv.DictReader(file)) == selected, "Existing export differs"
    else:
        with output.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(selected)
    with output.open(encoding="utf-8-sig", newline="") as file:
        assert list(csv.DictReader(file)) == selected
    print(output)
    print("Verified: 210 unique questions, 14 categories x 15; no train/validation overlap")
    for category, count in sorted(Counter(row["category"] for row in selected).items()):
        print(f"{category}: {count}")


if __name__ == "__main__":
    main()
