"""Isolated Python execution with a timeout and normal-completion check."""

import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path


def run_python(source: str, timeout: float = 5.0) -> tuple[bool, str]:
    marker = f"AGENDA_COMPLETED_{uuid.uuid4().hex}"
    # A separate namespace keeps candidate definitions out of the runner.
    runner = (
        "import json, sys\n"
        "source = json.loads(sys.stdin.read())\n"
        "exec(compile(source, '<candidate>', 'exec'), {'__name__': '__main__'})\n"
        f"print('\\n' + {marker!r}, flush=True)\n"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="agenda_python_") as directory:
            script = Path(directory) / "runner.py"
            script.write_text(runner, encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-I", str(script)], cwd=directory,
                input=json.dumps(source), capture_output=True,
                encoding="utf-8", errors="replace", timeout=timeout, check=False,
            )
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout:g}s"
    except OSError as error:
        return False, f"evaluator_error: {error}"
    if completed.returncode == 0 and marker in completed.stdout.splitlines():
        return True, ""
    detail = (completed.stderr or completed.stdout).strip()
    return False, detail[-4000:] or "Execution ended without completing tests"
