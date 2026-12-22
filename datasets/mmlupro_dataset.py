import glob
import io
import os
import re
import tokenize
import pandas as pd
from typing import Union, List, Literal, Any, Dict
import numpy as np
from abc import ABC


class MMLUProDataset(ABC):
    def __init__(self,
        split: Union[Literal['validation'], Literal['test']],
        ) -> None:

        self._split = split

        data_path = f"./datasets/MMLU-Pro/{self._split}.csv"
        self._total_df: pd.DataFrame = self._load_data(data_path, self._split)

    @staticmethod
    def get_domain() -> str:
        return 'mmlupro'

    @staticmethod
    def _load_data(
        data_path: str,
        split: str,
        ) -> pd.DataFrame:

        rng = np.random.default_rng(888)

        print(f"Loading MMLU-Pro {split} data from: {data_path}")

        # MMLU-Pro CSV format:
        # question_id, question, options, answer, answer_index, cot_content, category, src
        names = ['question_id', 'question', 'options', 'answer', 'answer_index', 'cot_content', 'category', 'src']

        total_df = pd.read_csv(data_path, header=0, names=names, encoding='utf-8')

        total_df = total_df.reset_index(drop=True)

        # Pseudorandom shuffle
        total_df = total_df.reindex(rng.permutation(total_df.index))

        print("Total number of questions: ", len(total_df))

        return total_df

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._total_df)

    def __getitem__(self, index: int) -> pd.DataFrame:
        record = self._total_df.iloc[index]
        assert isinstance(record, pd.DataFrame) or isinstance(record, pd.Series)
        return record

    @staticmethod
    def _decode_option_token(token_text: str) -> str:
        quote = token_text[0]
        content = token_text[1:-1]
        decoded = []
        index = 0
        while index < len(content):
            char = content[index]
            if char == "\\" and index + 1 < len(content):
                next_char = content[index + 1]
                if next_char in {quote, "\\"}:
                    decoded.append(next_char)
                else:
                    decoded.extend((char, next_char))
                index += 2
                continue
            decoded.append(char)
            index += 1
        return "".join(decoded)

    @staticmethod
    def _parse_options(options_str: str) -> List[str]:
        """
        Parse the options string from MMLU-Pro CSV into a list of option texts.
        The local CSV stores quoted strings separated by whitespace, without
        the commas required by an ordinary Python list.
        """
        if not isinstance(options_str, str) or not options_str.strip():
            return []

        options = []
        try:
            for token in tokenize.generate_tokens(io.StringIO(options_str).readline):
                if token.type != tokenize.STRING:
                    continue
                options.append(MMLUProDataset._decode_option_token(token.string))
        except (tokenize.TokenError, ValueError, SyntaxError, IndexError):
            return []
        return options

    @staticmethod
    def record_to_input(record: pd.DataFrame) -> Dict[str, Any]:
        """
        Convert a record to input format for MMLU-Pro.
        MMLU-Pro has 10 options (A-J) instead of 4 (A-D).
        """
        options = MMLUProDataset._parse_options(record['options'])
        if not 2 <= len(options) <= 10:
            raise ValueError(
                f"Expected 2-10 MMLU-Pro options, got {len(options)} "
                f"for question {record.get('question_id', '<unknown>')}"
            )

        # Build the question string with all options
        option_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
        option_str = ""
        for i, (label, opt) in enumerate(zip(option_labels, options)):
            if i < len(options):
                option_str += f"Option {label}: {opt}\n"

        demo_question = (
            f"{record['question']}\n"
            f"{option_str}"
        )
        input_dict = {"task": demo_question}
        return input_dict

    def str_task_to_input(self, task: str) -> Dict[str, Any]:
        return {"task": task}

    def postprocess_answer(self, answer: Union[str, List[Any]]) -> str:
        """
        Normalize model answers into a single option letter (A/B/C/D/E/F/G/H/I/J).
        Return an empty string when no unambiguous option is found.
        """

        # --- flatten one-level lists/tuples and pick first non-empty element ---
        if isinstance(answer, (list, tuple)):
            picked = ""
            for item in answer:
                if item is None:
                    continue
                if isinstance(item, (list, tuple)):
                    if len(item) == 0:
                        continue
                    item = item[0]
                s = "" if item is None else str(item)
                if s.strip():
                    picked = s
                    break
            answer = picked

        # ensure string
        if answer is None:
            return ""

        if not isinstance(answer, str):
            answer = str(answer)

        s = answer.strip()
        if not s:
            return ""

        if "FINAL_ANSWER" in s:
            from PrePrune.utils.answer_contract import parse_final_answer
            return parse_final_answer(s)

        # remove box/control tokens
        s = s.replace("<|begin_of_box|>", " ").replace("<|end_of_box|>", " ")

        first_line = next((line.strip() for line in s.splitlines() if line.strip()), "")
        m = re.fullmatch(
            r'(?i)(?:(?:final\s+)?answer\s*(?:is|:)?\s*|option\s*[:\.]?\s*)?'
            r'[\(\[]?([A-J])[\)\]\.:]?',
            first_line,
        )
        if m:
            return m.group(1).upper()

        explicit = re.findall(
            r'(?i)\b(?:final\s+answer|answer|option)\b\s*(?:is|:|\.)?\s*'
            r'[\(\[]?([A-J])(?:[\)\]])?(?![A-Za-z0-9])',
            s,
        )
        return explicit[-1].upper() if explicit else ""

    @staticmethod
    def record_to_target_answer(record: pd.DataFrame) -> str:
        """
        Get the correct answer from the record.
        MMLU-Pro stores the answer as a letter (A, B, C, ... J).
        """
        correct_answer = record['answer']
        assert isinstance(correct_answer, str), (
            f"String expected but got {correct_answer} "
            f"of type {type(correct_answer)} (2)" \
            f" record={record}")
        # Normalize to uppercase
        return correct_answer.strip().upper()
