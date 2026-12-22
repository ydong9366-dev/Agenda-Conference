"""Strict answer contract for new MMLU-Pro agent traces."""

import re

ANSWER_CONTRACT = "mmlupro_final_answer_v1"


def parse_final_answer(text):
    text = str(text).strip()
    markers = re.findall(r"FINAL_ANSWER\s*:", text)
    match = re.search(r"(?:^|\n)FINAL_ANSWER: ([A-J])\s*$", text)
    if len(markers) != 1 or match is None:
        return ""
    # A leading option conflicts with the reasoning-first contract, even if equal.
    if re.fullmatch(r"[A-J][.:]?", text.splitlines()[0].strip()):
        return ""
    return match.group(1)
