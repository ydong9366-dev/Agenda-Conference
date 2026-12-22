#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import List

from PrePrune.tools.coding.process_runner import run_python
from PrePrune.tools.coding.executor_types import ExecuteResult, Executor


def execute_code_get_return(code: str):
    local_vars = {}
    try:
        exec(code, {}, local_vars)
        if 'answer' in local_vars:
            return local_vars['answer']
        else:
            return None
    except Exception as e:
        return f"Error occurred: {e}"

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        # Combine function code and assert statement
        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]

        # Run the tests and collect the results
        success_tests = []
        failed_tests = []
        is_passing = bool(tests)
        num_tests = len(func_test_list)
        for i in range(num_tests):
            passed, error = run_python(func_test_list[i], timeout)
            if passed:
                success_tests.append(tests[i])
            else:
                failed_tests.append(f"{tests[i]} # error: {error}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        if not tests:
            feedback = "No internal tests available; correctness is unverified."
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """
        Evaluates the implementation on Human-Eval Python.

        probably should be written in a dataset-agnostic way but not now
        """
        
        code = f"""{func}

{test}

check({name})
    """
        return run_python(code, timeout)[0]
