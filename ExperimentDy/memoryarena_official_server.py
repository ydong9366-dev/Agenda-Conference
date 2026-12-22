"""Run in the official MemoryArena Python environment, outside Agenda imports.

python -I /path/to/this/file.py --config /path/to/official_env.json
Only this process sees targets; HTTP responses expose allowlisted observations.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from ExperimentDy.memoryarena_metrics import capture_usage, instrument_resource
else:
    # -I omits both the project root and script directory from sys.path.
    # Load this sibling explicitly; adding Agenda's root would shadow HF datasets.
    _metrics_spec = importlib.util.spec_from_file_location(
        "memoryarena_metrics", Path(__file__).with_name("memoryarena_metrics.py"))
    _metrics = importlib.util.module_from_spec(_metrics_spec)
    _metrics_spec.loader.exec_module(_metrics)
    capture_usage = _metrics.capture_usage
    instrument_resource = _metrics.instrument_resource

OFFICIAL_REVISION = "6cd9de14b71915e39ac742a20dc33785e14b6aab"
OFFICIAL_ENV_HASH = "48c8a3d8a0e638516fc22f0d13c4ef5085f01df86c7f45cf0e20db69977661ae"
SUPPORTED_SUBSETS = {
    "formal_reasoning_math", "formal_reasoning_phys", "group_travel_planner",
    "progressive_search", "bundled_shopping",
}


def attached_webshop(config):
    """Attach a fresh task client to an existing simulator, never POST /create."""
    import requests
    from env.env_systems.webshop_env import WebShopEnvironment
    from env.env_systems.web_shopping_env.webshop_plus_client import WebshopPlusEnvClient, WebshopAdapter
    from env.env_systems.web_shopping_env.runtime.controller import BaseEnvClient

    class AttachedEnvironment(WebShopEnvironment):
        def _ensure_client(self):
            if self._client is not None:
                return
            env_id = int(self.config["existing_env_id"])
            response = requests.get(self.upstream_env_server_base + "/list_envs", timeout=self.timeout)
            response.raise_for_status()
            if env_id not in response.json():
                raise RuntimeError(f"WebShop environment {env_id} is absent; create it in window A first")
            client = WebshopPlusEnvClient.__new__(WebshopPlusEnvClient)
            BaseEnvClient.__init__(client, action_format=self.action_format)
            client.env_server_base = self.upstream_env_server_base
            client.timeout = self.timeout
            client.data_len = 1
            client.env_id = env_id
            client.repo_root = self.task_file.parent
            client.conversation_start = WebshopAdapter.conversation_start_dict[client.action_format]
            client._init_task_state(str(self.task_file), self.max_rounds, self.enable_feedback,
                                    str(self.product_catalog_dir), str(self.domain_data_path))
            post = client._post

            def isolated_post(path, data):
                # Upstream reset(0) retains done/reward in its session dictionary.
                # None asks the simulator for a fresh random session instead.
                if path == "reset":
                    data = {**data, "session_id": None}
                return post(path, data)

            client._post = isolated_post
            self._client = client

    return AttachedEnvironment({**config, "reuse_env": True})


def parse_action(text):
    if not isinstance(text, str):
        raise ValueError("Action must be text")
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    action = json.loads(text)
    if not isinstance(action, dict) or action.get("type") not in {"tool", "final"}:
        raise ValueError('Expected {"type":"tool",...} or {"type":"final","answer":"..."}')
    if action["type"] == "final" and not isinstance(action.get("answer"), str):
        raise ValueError("Final answer must be text")
    if action["type"] == "tool" and (
            not isinstance(action.get("name"), str) or not isinstance(action.get("arguments"), dict)):
        raise ValueError("Tool requires name and arguments")
    return action


def parse_reasoning_verdict(text):
    """Extract the judge's first explicit yes/no verdict."""
    match = re.search(r"\b(yes|no)\b", str(text).strip().lower())
    if not match:
        raise RuntimeError("Official reasoning judge returned no yes/no verdict")
    return match.group(1) == "yes", match.group(1)


class OfficialRuntime:
    """Use upstream tools and graders, with Agenda supplying agent actions."""

    def __init__(self, config):
        self.config = config
        enabled = config.get("enabled_subsets", sorted(SUPPORTED_SUBSETS))
        if not isinstance(enabled, list) or not enabled or not set(enabled) <= SUPPORTED_SUBSETS:
            raise ValueError("enabled_subsets must be a non-empty list of supported subsets")
        self.enabled_subsets = enabled
        self.root = Path(config["official_root"]).resolve()
        if not (self.root / "env/env_systems/math_env.py").is_file():
            raise FileNotFoundError("official_root must point to the MemoryArena checkout")
        sys.path.insert(0, str(self.root))
        self.active = {}
        self.start_lock = threading.Lock()
        self.math = self.travel_tools = self.searcher = self.judge_client = None

    def identity(self):
        hasher = hashlib.sha256()
        for path in sorted((self.root / "env").rglob("*.py")):
            hasher.update(path.relative_to(self.root).as_posix().encode())
            hasher.update(path.read_bytes().replace(b"\r\n", b"\n"))
        return {"ready": True, "official_revision": OFFICIAL_REVISION,
                "source_hash": hasher.hexdigest(),
                "config_hash": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()}

    def check_assets(self):
        import glob
        missing = []
        if "group_travel_planner" in self.enabled_subsets:
            db = Path(self.config["travel_database"])
            for name in ("flights/clean_Flights_2022.csv", "restaurants/clean_restaurant_2022.csv",
                         "accommodations/clean_accommodations_2022.csv", "attractions/attractions.csv",
                         "googleDistanceMatrix/distance.csv", "background/citySet_with_states.txt"):
                if not (db / name).is_file():
                    missing.append(str(db / name))
        if "progressive_search" in self.enabled_subsets:
            for name in ("index_path", "id_map_path", "corpus_path"):
                if not glob.glob(self.config["search"][name]):
                    missing.append(self.config["search"][name])
        if ("bundled_shopping" in self.enabled_subsets
                and not list(Path(self.config["shopping"]["product_catalog_dir"]).glob("*.json"))):
            missing.append(self.config["shopping"]["product_catalog_dir"])
        if missing:
            raise FileNotFoundError("Official environment assets missing:\n" + "\n".join(missing))

    def preflight(self):
        """Load real assets before any graph/LLM rollout; no dummy fallback."""
        if self.identity()["source_hash"] != OFFICIAL_ENV_HASH:
            raise ValueError(f"Use the verified official checkout at {OFFICIAL_REVISION}")
        self.check_assets()
        if {"formal_reasoning_math", "formal_reasoning_phys"} & set(self.enabled_subsets):
            from env.env_systems.math_env import MathEnvironment
            self.math = MathEnvironment(self.config["reasoning"])
            backend_client = getattr(self.math.llm_backend, "client", None)
            if self.config["reasoning"].get("backend", "openai") == "openai":
                instrument_resource(backend_client.chat.completions, "reasoning_judge")
        if "group_travel_planner" in self.enabled_subsets:
            from env.env_systems.travel_planner_env.tool_executor import ToolExecutor
            self.travel_tools = ToolExecutor(db_path=self.config["travel_database"])
        if "progressive_search" in self.enabled_subsets:
            from env.env_systems.web_search_env.searcher.searchers.openai_searcher import OpenAISearcher
            from openai import OpenAI
            self.searcher = OpenAISearcher(SimpleNamespace(**self.config["search"]))
            self.judge_client = OpenAI()
            instrument_resource(self.searcher.client.embeddings, "search_embedding")
            instrument_resource(self.judge_client.responses, "search_judge")
            instrument_resource(self.judge_client.chat.completions, "search_judge")
        if "bundled_shopping" in self.enabled_subsets:
            import requests
            from env.env_systems.web_shopping_env.runtime.reward_helpers import load_catalog
            catalog_dir = Path(self.config["shopping"]["product_catalog_dir"])
            self.catalog = load_catalog(catalog_dir)
            if not self.catalog.name_by_asin:
                raise ValueError("Shopping product catalog is empty")
            response = requests.get(self.config["shopping"]["upstream_env_server_base"].rstrip("/")
                                    + "/docs", timeout=10)
            response.raise_for_status()
        return {**self.identity(), "subsets": self.enabled_subsets}

    def start(self, group, index):
        with self.start_lock:
            return self._start(group, index)

    def _start(self, group, index):
        row, subset = group["record"], group["subset"]
        if subset not in self.enabled_subsets:
            raise ValueError(f"Subset is disabled in this server: {subset}")
        question, target = row["questions"][index], row["answers"][index]
        state = {"subset": subset, "question": question, "target": target}
        session_id = uuid.uuid4().hex
        instruction = ('Reply with one JSON object: {"type":"tool","name":"NAME",'
                       '"arguments":{...}} or {"type":"final","answer":"TEXT"}.')
        observation = ""
        if subset.startswith("formal_reasoning_"):
            instruction = ('Solve the current problem. Reply with '
                           '{"type":"final","answer":"your derivation and final answer"}.')
        elif subset == "group_travel_planner":
            from env.env_systems.travel_planner_env.tool_schemas import TOOLS
            from env.env_systems.travel_planner_env.prompts import AGENT_SYSTEM_PROMPT
            from env.env_systems.travel_planner_env.data_loader import _extract_name
            state["name"] = _extract_name(question)
            instruction += "\n" + AGENT_SYSTEM_PROMPT + "\nTools:\n" + json.dumps(TOOLS)
        elif subset == "progressive_search":
            instruction += ('\nTools: search arguments {"query":"..."}; '
                            'get_document arguments {"docid":"..."}.')
        elif subset == "bundled_shopping":
            attached = "existing_env_id" in self.config["shopping"]
            if attached and any(s["subset"] == subset for s in self.active.values()):
                raise RuntimeError("Shared WebShop environment is busy; close the previous session first")
            from env.env_systems.webshop_env import WebShopEnvironment
            from env.env_systems.web_shopping_env.runtime.runner.task_files import (
                _reconstruct_task_def_from_hf_row, build_single_step_task,
            )
            task = build_single_step_task(_reconstruct_task_def_from_hf_row(row), index, question)
            temp = tempfile.TemporaryDirectory(prefix="agenda_memoryarena_")
            path = Path(temp.name) / "task.json"
            path.write_text(json.dumps(task), encoding="utf-8")
            state["temp"] = temp
            state["gt_step"] = task["steps"][0]
            try:
                factory = attached_webshop if attached else WebShopEnvironment
                env = factory({**self.config["shopping"], "task_file": str(path),
                                         "reuse_env": False, "enable_feedback": False,
                                         "bootstrap_upstream_env": False, "restart_upstream_env": False})
                state["env"] = env
                initial = env.reset(0)
                observation = initial["state"]
            except Exception:
                if "env" in state:
                    state["env"].close()
                temp.cleanup()
                raise
            instruction = "Reply with exactly one WebShop action: search[...] or click[...]."
        else:
            raise ValueError(f"Unsupported subset: {subset}")
        self.active[session_id] = state
        # Never return upstream reset dictionaries (travel answers, shopping targets).
        return {"session_id": session_id, "instruction": instruction, "observation": observation}

    def judge_reasoning(self, question, answer, target, subset):
        prompt = (
            "Judge whether the candidate answer correctly answers the problem. "
            "The candidate may use a different but valid derivation, notation, "
            "or equivalent final form from the reference answer. For physics, "
            "check the physical reasoning, equations, units, and final result. "
            "For mathematics, check the proof or reasoning and conclusion. "
            "Respond with exactly YES or NO on the first line, followed by an "
            "optional brief explanation.\n\n"
            f"Domain: {subset}\nProblem:\n{question}\n\n"
            f"Candidate answer:\n{answer}\n\nReference answer:\n{target}"
        )
        output = self.math.llm_backend.chat(
            messages=[
                {"role": "system", "content": "You are a strict but fair answer correctness judge."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config["reasoning"].get("temperature", 0.0),
        )
        return parse_reasoning_verdict(output)

    def step(self, session_id, text):
        with capture_usage() as usage:
            result = self._step(session_id, text)
        result["usage"] = usage
        result["usage_available"] = (self.active[session_id]["subset"] not in
                                     {"formal_reasoning_math", "formal_reasoning_phys"}
                                     or self.config.get("reasoning", {}).get("backend", "openai") == "openai")
        return result

    def _step(self, session_id, text):
        state = self.active[session_id]
        subset = state["subset"]
        if state.get("done"):
            raise ValueError("Session already ended")
        if subset == "bundled_shopping":
            if not re.fullmatch(r"(?:search|click)\[[\s\S]*\]", text.strip()):
                return {"done": False, "observation": "Invalid action; use search[...] or click[...]."}
            observation, _, done, info = state["env"].step(text, need_judge=False)
            if not done:
                return {"done": False, "observation": observation["state"]}
            from env.env_systems.web_shopping_env.runtime.reward_helpers import compute_reward_for_step
            from env.env_systems.web_shopping_env.runtime.runner.summary_build import summarize_step_from_final_state
            summary = summarize_step_from_final_state(state["gt_step"], 1, info["final_state"])
            # The upstream summary falls back to "Product N" when the item catalog
            # is unavailable. Use the already validated reward catalog instead.
            summary["target_name"] = self.catalog.name_by_asin.get(str(state["gt_step"]["target_asin"]).upper())
            summary["purchased_name"] = self.catalog.name_by_asin.get(str(summary.get("purchased_asin", "")).upper())
            reward_info = compute_reward_for_step(summary, state["gt_step"], self.catalog)
            reward = float(reward_info["reward"])
            # Do not return the reward components or summary: both contain targets.
            visible = "Purchases: " + json.dumps(observation["purchases"])
            metrics = {"success": reward_info["success"]}
        else:
            try:
                action = parse_action(text)
            except (ValueError, json.JSONDecodeError):
                return {"done": False, "observation": "Invalid action JSON; follow the supplied schema."}
            if action["type"] == "tool":
                name, arguments = action["name"], action["arguments"]
                if subset == "group_travel_planner":
                    observation = self.travel_tools.execute(name, arguments)
                elif subset == "progressive_search" and name == "search":
                    if not isinstance(arguments.get("query"), str):
                        return {"done": False, "observation": "search requires a query string"}
                    observation = self.searcher.search(arguments["query"], 10)
                elif subset == "progressive_search" and name == "get_document":
                    observation = self.searcher.get_document(str(arguments.get("docid", "")))
                else:
                    observation = "Unsupported tool for this task"
                return {"done": False, "observation": observation}
            answer = action["answer"]
            if subset.startswith("formal_reasoning_"):
                correct, judge_text = self.judge_reasoning(
                    state["question"], answer, str(state["target"]), subset)
                reward, metrics = float(correct), {"success": bool(correct), "judge": judge_text}
            elif subset == "group_travel_planner":
                from env.env_systems.travel_env import _parse_person_plan_from_result
                from env.env_systems.travel_planner_env.eval import check_person_full_pass
                plan = _parse_person_plan_from_result(answer, state["name"])
                reward = float(check_person_full_pass(state["target"], plan))
                metrics = {"success": bool(reward)}
            else:
                from env.env_systems.browsecomp_plus_env import BrowseCompPlusEnvironment
                verdict = BrowseCompPlusEnvironment.evaluate_answer_with_judge(
                    self.judge_client, state["question"], answer, state["target"],
                    model=self.config["search_judge_model"])
                if verdict.get("parse_error"):
                    raise RuntimeError("Official search judge returned an invalid verdict")
                reward, metrics = float(verdict["correct"]), {"success": bool(verdict["correct"])}
            visible = answer
        if not math.isfinite(reward) or not 0 <= reward <= 1:
            raise RuntimeError("Invalid official reward")
        state["done"] = True
        return {"done": True, "observation": visible, "reward": reward, "metrics": metrics}

    def close(self, session_id):
        state = self.active.pop(session_id)
        try:
            if "env" in state:
                state["env"].close()
        finally:
            if "temp" in state:
                state["temp"].cleanup()
        return {"closed": True}


def create_app(runtime):
    from fastapi import FastAPI, HTTPException, Request
    app = FastAPI(title="Agenda adapter for official MemoryArena")
    instance = uuid.uuid4().hex
    responses = OrderedDict()
    request_lock = threading.Lock()

    def invoke(request, operation, body):
        expected = request.headers.get("X-Environment-Instance")
        if expected and expected != instance:
            raise HTTPException(409, "Environment restarted; resume from a group checkpoint")
        request_id = request.headers.get("X-Request-ID")
        fingerprint = hashlib.sha256(json.dumps([operation, body], sort_keys=True).encode()).hexdigest()
        with request_lock:
            if request_id in responses:
                previous, result, error = responses[request_id]
                if previous != fingerprint:
                    raise HTTPException(409, "Request ID reused with different payload")
            else:
                result, error = None, None
                try:
                    result = getattr(runtime, operation)(**body)
                except Exception as exc:
                    error = type(exc).__name__
                if request_id:
                    responses[request_id] = (fingerprint, result, error)
                    if len(responses) > 128:
                        responses.popitem(last=False)
            if error:
                raise HTTPException(500, detail=error)
            return result

    @app.get("/health")
    def health():
        return {**runtime.identity(), "instance_id": instance, "idempotent_requests": True}

    @app.post("/start")
    def start(body: dict, request: Request):
        return invoke(request, "start", {"group": body["group"], "index": body["index"]})

    @app.post("/step")
    def step(body: dict, request: Request):
        return invoke(request, "step", {"session_id": body["session_id"], "text": body["action"]})

    @app.post("/close")
    def close(body: dict, request: Request):
        return invoke(request, "close", {"session_id": body["session_id"]})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    runtime = OfficialRuntime(config)
    print(json.dumps(runtime.preflight()))
    if not args.check:
        import uvicorn
        uvicorn.run(create_app(runtime), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
