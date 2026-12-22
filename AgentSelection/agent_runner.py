"""Run one task against one agent and evaluate the response."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI

from AgentSelection.data_loader import TaskRecord
from AgentSelection.model_config import BASE_MODEL
from PrePrune.tools.coding.process_runner import run_python


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    name: str
    description: str
    score: Optional[float] = None
    score_source: str = "unknown"


class AgentRunner:
    """OpenAI-compatible runner with dataset-aware answer evaluation."""

    def __init__(
        self,
        prompt_set: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = BASE_MODEL,
        temperature: float = 0.0,
        timeout: float = 180.0,
        evaluation_timeout: float = 5.0,
    ) -> None:
        self.prompt_set = prompt_set
        self.model = model
        self.temperature = temperature
        self.evaluation_timeout = evaluation_timeout
        resolved_api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_api_key:
            raise ValueError("API key is required; use --api-key or DEEPSEEK_API_KEY")
        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=base_url or os.getenv("DEEPSEEK_BASE_URL"),
            timeout=timeout,
            max_retries=0,
        )

    def run(
        self,
        task: TaskRecord,
        agent: AgentSpec,
        agent_score: Optional[float] = None,
        agent_score_source: Optional[str] = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        effective_score = agent.score if agent_score is None else agent_score
        effective_score_source = agent_score_source or agent.score_source
        result: dict[str, Any] = {
            "task_id": task.task_id,
            "dataset": task.dataset,
            "split": task.split,
            "task_text": task.prompt,
            "reference_answer": task.reference_answer,
            "task_category": (
                task.metadata.get("category")
                or task.metadata.get("subject")
                or task.metadata.get("domain")
            ),
            "agent_id": agent.agent_id,
            "agent_name": agent.name,
            "agent_description": agent.description,
            "agent_score": effective_score,
            "agent_prior_score": agent.score,
            "agent_score_source": effective_score_source,
            "model": self.model,
            "raw_answer": "",
            "parsed_answer": None,
            "agent_correct": 0,
            "evaluation_status": "not_evaluated",
            "evaluation_error": None,
            "request_status": "failed",
            "error": None,
            "latency_seconds": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }

        try:
            messages = self._build_messages(task.prompt, agent.name)
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            raw_answer = completion.choices[0].message.content or ""
            parsed_answer, correct, evaluation_error = evaluate_task_answer(
                raw_answer,
                task,
                agent_name=agent.name,
                evaluation_timeout=self.evaluation_timeout,
            )
            result.update(
                {
                    "raw_answer": raw_answer,
                    "parsed_answer": parsed_answer,
                    "agent_correct": int(correct),
                    "evaluation_status": "passed" if correct else "failed",
                    "evaluation_error": evaluation_error,
                    "request_status": "success",
                }
            )
            usage = getattr(completion, "usage", None)
            if usage:
                result.update(
                    {
                        "prompt_tokens": getattr(usage, "prompt_tokens", None),
                        "completion_tokens": getattr(usage, "completion_tokens", None),
                        "total_tokens": getattr(usage, "total_tokens", None),
                    }
                )
        except Exception as error:  # 单条失败不应中断整批数据采集
            result["error"] = f"{type(error).__name__}: {error}"
        finally:
            result["latency_seconds"] = round(time.perf_counter() - started, 4)

        return result

    def _build_messages(self, task_text: str, agent_name: str) -> list[dict[str, str]]:
        system_prompt = self.prompt_set.get_description(agent_name)
        try:
            constraint = self.prompt_set.get_constraint(agent_name)
        except TypeError:
            constraint = self.prompt_set.get_constraint()
        try:
            user_prompt = self.prompt_set.get_answer_prompt(task_text, agent_name)
        except TypeError:
            user_prompt = self.prompt_set.get_answer_prompt(task_text)
        return [
            {"role": "system", "content": f"{system_prompt}\n{constraint}"},
            {"role": "user", "content": user_prompt},
        ]


def evaluate_answer(
    raw_answer: str,
    reference_answer: Optional[str],
    dataset: str,
) -> tuple[Optional[str], bool]:
    """Return a normalized answer and whether it matches the reference."""

    if reference_answer is None:
        return raw_answer.strip() or None, False

    dataset_name = dataset.lower().replace("_", "-")
    if dataset_name in {"mmlu", "mmlu-pro", "mmlupro"}:
        parsed = _parse_choice(raw_answer, reference_answer)
        return parsed, parsed == reference_answer.strip().upper()
    if dataset_name in {"gsm8k", "gsm-8k"}:
        parsed = _parse_number(raw_answer)
        expected = _parse_number(reference_answer)
        return parsed, parsed is not None and parsed == expected

    parsed = " ".join(raw_answer.strip().lower().split())
    expected = " ".join(reference_answer.strip().lower().split())
    return parsed or None, parsed == expected


def evaluate_task_answer(
    raw_answer: str,
    task: TaskRecord,
    evaluation_timeout: float = 5.0,
    agent_name: Optional[str] = None,
) -> tuple[Optional[str], bool, Optional[str]]:
    """Evaluate a response using the evaluator required by the dataset."""

    if task.dataset.lower().replace("_", "-") in {"humaneval", "human-eval"}:
        return evaluate_humaneval(raw_answer, task, evaluation_timeout)

    if (
        task.dataset.lower().replace("_", "-") in {"gsm8k", "gsm-8k"}
        and agent_name == "Programming Expert"
    ):
        return evaluate_gsm8k_program(raw_answer, task, evaluation_timeout)

    parsed_answer, correct = evaluate_answer(
        raw_answer,
        task.reference_answer,
        task.dataset,
    )
    return parsed_answer, correct, None if correct else "answer_mismatch"


def evaluate_gsm8k_program(
    raw_answer: str,
    task: TaskRecord,
    evaluation_timeout: float = 5.0,
) -> tuple[Optional[str], bool, Optional[str]]:
    """Execute a GSM8K programming-agent answer and compare its ``answer``."""

    code = extract_python_code(raw_answer)
    if not code:
        return None, False, "no_python_code_found"

    marker = "__AGENT_SELECTION_ANSWER__"
    source = f"{code}\nprint({marker!r} + repr(answer))\n"
    try:
        with tempfile.TemporaryDirectory(prefix="agent_selection_gsm8k_") as temp_dir:
            script_path = Path(temp_dir) / "candidate.py"
            script_path.write_text(source, encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=temp_dir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=evaluation_timeout,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return code, False, f"timeout_after_{evaluation_timeout:g}s"
    except OSError as error:
        return code, False, f"evaluator_error: {error}"

    if completed.returncode != 0:
        error_output = (completed.stderr or completed.stdout).strip()
        error_output = error_output[-4000:] if error_output else "unknown_execution_error"
        return code, False, error_output

    output_lines = (completed.stdout or "").splitlines()
    answer_lines = [line for line in output_lines if line.startswith(marker)]
    if not answer_lines:
        return code, False, "answer_variable_not_found"

    executed_answer = answer_lines[-1][len(marker):].strip()
    parsed = _parse_number(executed_answer)
    expected = _parse_number(task.reference_answer or "")
    if parsed is None:
        return executed_answer or None, False, "answer_is_not_numeric"
    return parsed, parsed == expected, None if parsed == expected else "answer_mismatch"


def evaluate_humaneval(
    raw_answer: str,
    task: TaskRecord,
    evaluation_timeout: float = 5.0,
) -> tuple[Optional[str], bool, Optional[str]]:
    """Run HumanEval's official tests against the generated implementation."""

    test_code = task.metadata.get("test")
    entry_point = task.metadata.get("entry_point")
    if not test_code or not entry_point:
        return None, False, "missing_humaneval_test_or_entry_point"

    code = extract_python_code(raw_answer, str(entry_point))
    if not code:
        return None, False, "no_python_code_found"

    # 模型生成的代码是不可信输入，因此放入独立 Python 进程并设置超时。
    # 这样可以把语法错误、运行时错误和无限循环转换为普通评估失败。
    # Official tests only define check; the local converted dataset calls test_check.
    try:
        test_tree = ast.parse(test_code)
    except (SyntaxError, TypeError):
        return None, False, "invalid_humaneval_test"
    if not any(isinstance(node, ast.FunctionDef) and node.name == "check"
               for node in test_tree.body):
        return None, False, "missing_humaneval_check"
    invokes_check = any(
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id in {"check", "test_check"}
        for node in test_tree.body
    )
    invocation = "" if invokes_check else f"\ncheck({entry_point})\n"
    try:
        prompt_tree = ast.parse(task.prompt)
    except SyntaxError:
        prompt_tree = ast.Module(body=[], type_ignores=[])
    # Restore only supplied imports, never the prompt's stub implementation.
    imports = "\n".join(ast.unparse(node) for node in prompt_tree.body
                        if isinstance(node, (ast.Import, ast.ImportFrom)))
    source = f"exec({imports!r})\nexec({code!r})\n{test_code}\n{invocation}"
    passed, error = run_python(source, evaluation_timeout)
    return code, passed, None if passed else error


def extract_python_code(raw_answer: str, entry_point: Optional[str] = None) -> Optional[str]:
    """Extract Python code from a fenced or plain-text model response."""

    if entry_point and "```" in raw_answer:
        blocks = re.findall(
            r"```([^\n`]*)\n(.*?)```", raw_answer, flags=re.DOTALL,
        )
        blocks = [body.strip() for language, body in blocks
                  if language.strip().lower() in {"", "python", "py"} and body.strip()]
        if not blocks:
            return None
        # Preserve imports/helpers across blocks; do not silently pick among alternatives.
        pattern = rf"(?m)^\s*def\s+{re.escape(entry_point)}\s*\("
        if sum(len(re.findall(pattern, block)) for block in blocks) > 1:
            return None
        return "\n\n".join(blocks)

    fenced_blocks = re.findall(
        r"```(?:python|py)?\s*\n?(.*?)```",
        raw_answer,
        flags=re.IGNORECASE | re.DOTALL,
    )
    candidates = fenced_blocks or [raw_answer]
    candidates = [candidate.strip() for candidate in candidates if candidate.strip()]
    if not candidates:
        return None

    # 优先使用包含 HumanEval 入口函数的代码块，避免把解释文字当成代码执行。
    for candidate in candidates:
        if entry_point and re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", candidate):
            return candidate

    candidate = max(candidates, key=len)
    lines = candidate.splitlines()
    code_start = next(
        (
            index
            for index, line in enumerate(lines)
            if re.match(
                r"\s*(?:from\s+\S+\s+import|import\s+\S+|def\s+|answer\s*=)",
                line,
            )
        ),
        None,
    )
    return "\n".join(lines[code_start:]).strip() if code_start is not None else None


def _parse_choice(raw_answer: str, reference_answer: str) -> Optional[str]:
    allowed = set("ABCDEFGHIJ")
    first_line = raw_answer.strip().splitlines()[0] if raw_answer.strip() else ""
    match = re.search(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", first_line, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    explicit = re.search(
        r"(?:answer|option|choice)\s*(?:is|:)?\s*([A-J])\b",
        raw_answer,
        re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1).upper()
    for match in re.finditer(r"\b([A-J])\b", raw_answer, re.IGNORECASE):
        choice = match.group(1).upper()
        if choice in allowed:
            return choice
    return None


def _parse_number(text: str) -> Optional[str]:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    if not matches:
        return None
    try:
        value = Decimal(matches[-1].replace(",", ""))
    except InvalidOperation:
        return None
    normalized = format(value, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"
