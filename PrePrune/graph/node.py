import asyncio
import os
import json
import re
import threading
from contextlib import contextmanager
from abc import ABC, abstractmethod
from typing import List, Any, Optional, Dict

from PrePrune.utils.id_utils import random_short_id


_MEMORY_FILE_LOCK = threading.Lock()
_STATE_RACE_LOCK = threading.Lock()
_ACTIVE_STATE_ROLES: Dict[str, int] = {}
_STATE_RACE_COUNT = 0


def reset_state_race_count():
    global _STATE_RACE_COUNT
    with _STATE_RACE_LOCK:
        _STATE_RACE_COUNT = 0
        _ACTIVE_STATE_ROLES.clear()


def get_state_race_count():
    with _STATE_RACE_LOCK:
        return _STATE_RACE_COUNT


@contextmanager
def detect_role_state_access(role: str, enabled: bool = False):
    global _STATE_RACE_COUNT
    if not enabled:
        yield
        return

    role = role or "<unknown>"
    with _STATE_RACE_LOCK:
        active_count = _ACTIVE_STATE_ROLES.get(role, 0)
        if active_count > 0:
            _STATE_RACE_COUNT += 1
            print(f"[STATE RACE DETECTED] role={role} count={_STATE_RACE_COUNT}")
        _ACTIVE_STATE_ROLES[role] = active_count + 1

    try:
        yield
    finally:
        with _STATE_RACE_LOCK:
            active_count = _ACTIVE_STATE_ROLES.get(role, 0)
            if active_count <= 1:
                _ACTIVE_STATE_ROLES.pop(role, None)
            else:
                _ACTIVE_STATE_ROLES[role] = active_count - 1


class Node(ABC):
    """
    Represents a processing unit within a graph-based framework.

    This class encapsulates the functionality for a node in a graph, managing
    connections to other nodes, handling inputs and outputs, and executing
    assigned operations. It supports both individual and aggregated processing modes.

    Attributes:
        id (uuid.UUID): Unique identifier for the node.
        agent_type(str): Associated agent name for node-specific operations.
        spatial_predecessors (List[Node]): Nodes that precede this node in the graph.
        spatial_successors (List[Node]): Nodes that succeed this node in the graph.
        inputs (List[Any]): Inputs to be processed by the node.
        outputs (List[Any]): Results produced after node execution.
        raw_inputs (List[Any]): The original input contains the question or math problem.
        last_memory (Dict[str,List[Any]]): Input and output of the previous timestamp.

    Methods:
        add_predecessor(operation):
            Adds a node as a predecessor of this node, establishing a directed connection.
        add_successor(operation):
            Adds a node as a successor of this node, establishing a directed connection.
        memory_update():
            Update the last_memory.
        get_spatial_info():
            Get all of the info from spatial spatial_predecessors.
        execute(**kwargs):
            Processes the inputs through the node's operation, handling each input individually.
        _execute(input, **kwargs):
            An internal method that defines how a single input is processed by the node. This method should be implemented specifically for each node type.
        _process_inputs(raw_inputs, spatial_info, temporal_info, **kwargs)->List[Any]:
            An internal medthod to process the raw_input, the spatial info and temporal info to get the final inputs.
    """

    def __init__(self,
                 id: Optional[str],
                 agent_name:str="",
                 domain:str="",
                 llm_name:str = "",
                 ):
        """
        Initializes a new Node instance.
        """
        self.id:str = id if id is not None else random_short_id(4)
        self.agent_name:str = agent_name
        self.domain:str = domain
        self.llm_name:str = llm_name
        self.spatial_predecessors: List[Node] = []
        self.spatial_successors: List[Node] = []
        self.temporal_predecessors: List[Node] = []
        self.temporal_successors: List[Node] = []
        self.inputs: List[Any] = []
        self.outputs: List[Any] = []
        self.raw_inputs: List[Any] = []
        self.role = ""
        self.last_memory: Dict[str,List[Any]] = {'inputs':[],'outputs':[],'raw_inputs':[]}
        self.memory_bank: List[Any] = []
        self.cmemory_bank: Dict[str, List[Any]] = {}
        self.last_prompt = {}  # 存储上一次的提示词 {system: ..., user: ...}
        memory_domain = (domain or "default").strip().lower().replace("-", "").replace("_", "")
        if not re.fullmatch(r"[a-z0-9]+", memory_domain):
            raise ValueError(f"Invalid memory dataset domain: {domain!r}")
        self.memory_file = os.path.abspath(os.path.join(os.path.dirname(__file__),
                "..",
                "..",
                "Memory",
                memory_domain,
                "intrinsic_memory.json"
            )
        )

    @property
    def node_name(self):
        return self.__class__.__name__

    def add_predecessor(self, operation: 'Node', st='spatial'):
        if st == 'spatial' and operation not in self.spatial_predecessors:
            self.spatial_predecessors.append(operation)
            operation.spatial_successors.append(self)
        elif st == 'temporal' and operation not in self.temporal_predecessors:
            self.temporal_predecessors.append(operation)
            operation.temporal_successors.append(self)

    def add_successor(self, operation: 'Node', st='spatial'):
        if st =='spatial' and operation not in self.spatial_successors:
            self.spatial_successors.append(operation)
            operation.spatial_predecessors.append(self)
        elif st == 'temporal' and operation not in self.temporal_successors:
            self.temporal_successors.append(operation)
            operation.temporal_predecessors.append(self)

    def remove_predecessor(self, operation: 'Node', st='spatial'):
        if st =='spatial' and operation in self.spatial_predecessors:
            self.spatial_predecessors.remove(operation)
            operation.spatial_successors.remove(self)
        elif st =='temporal' and operation in self.temporal_predecessors:
            self.temporal_predecessors.remove(operation)
            operation.temporal_successors.remove(self)

    def remove_successor(self, operation: 'Node', st='spatial'):
        if st =='spatial' and operation in self.spatial_successors:
            self.spatial_successors.remove(operation)
            operation.spatial_predecessors.remove(self)
        elif st =='temporal' and operation in self.temporal_successors:
            self.temporal_successors.remove(operation)
            operation.temporal_predecessors.remove(self)

    def clear_connections(self):
        self.spatial_predecessors: List[Node] = []
        self.spatial_successors: List[Node] = []
        self.temporal_predecessors: List[Node] = []
        self.temporal_successors: List[Node] = []

    def update_memory(self):
        self.last_memory['inputs'] = self.inputs
        self.last_memory['outputs'] = self.outputs
        self.last_memory['raw_inputs'] = self.raw_inputs

    def _safe_role_filename(self) -> str:
        role = self.role or "unknown"
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", role).strip("_") or "unknown"

    def _normalize_imemory(self, payload: Any) -> List[Any]:
        if payload is None:
            return []
        if isinstance(payload, list):
            return payload
        return [payload]

    def _normalize_cmemory(self, payload: Any) -> Dict[str, List[Any]]:
        if not isinstance(payload, dict):
            return {}

        normalized: Dict[str, List[Any]] = {}
        for peer_role, records in payload.items():
            if records is None:
                normalized[peer_role] = []
            elif isinstance(records, list):
                normalized[peer_role] = records
            else:
                normalized[peer_role] = [records]
        return normalized

    def _load_memory_payload(self, payload: Any):
        if payload is None:
            self.memory_bank = []
            self.cmemory_bank = {}
            return self.memory_bank

        if isinstance(payload, dict) and ("IMemory" in payload or "CMemory" in payload):
            self.memory_bank = self._normalize_imemory(payload.get("IMemory"))
            self.cmemory_bank = self._normalize_cmemory(payload.get("CMemory"))
            return self.memory_bank

        if isinstance(payload, list):
            self.memory_bank = payload
            self.cmemory_bank = {}
            return self.memory_bank

        if isinstance(payload, dict):
            self.memory_bank = [payload]
            self.cmemory_bank = {}
            return self.memory_bank

        self.memory_bank = []
        self.cmemory_bank = {}
        return self.memory_bank

    def get_memory_snapshot(self) -> Dict[str, Any]:
        return {
            "IMemory": self.memory_bank[0] if self.memory_bank else {},
            "CMemory": self.cmemory_bank,
        }

    def get_cmemory_for_peer(self, peer_role: str) -> List[Any]:
        return self.cmemory_bank.get(peer_role, [])

    def _record_cmemory(self, task: Any):
        if not self.last_prompt:
            return

        self_output = self.outputs[0] if self.outputs else ""
        collaboration_sources = [
            ("spatial_info", "spatial"),
            ("temporal_info", "temporal"),
        ]

        for prompt_key, relation in collaboration_sources:
            for peer_id, info in self.last_prompt.get(prompt_key, {}).items():
                peer_output = info.get("output", "")
                text = str(peer_output).strip() if peer_output is not None else ""
                if not text or text.lower() in {"none", "null", "accept"}:
                    continue
                # Reject only obvious choice-only messages, not short numeric or code answers.
                choice_text = text.strip("`*_ \n\r\t")
                if re.fullmatch(
                    r"(?i:(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]?\s*)?)"
                    r"[\(\[]?[A-J][\)\]]?[.!]?",
                    choice_text,
                ):
                    continue
                peer_role = info.get("role") or peer_id
                record = {
                        "task": task,
                        "self_role": self.role,
                        "self_output": self_output,
                        "peer_id": peer_id,
                        "peer_role": peer_role,
                        "peer_output": peer_output,
                        "relation": relation,
                    }
                records = self.cmemory_bank.setdefault(peer_role, [])
                identity = {k: v for k, v in record.items() if k != "peer_id"}
                if any(isinstance(old, dict) and
                       {k: v for k, v in old.items() if k != "peer_id"} == identity
                       for old in records):
                    continue
                records.append(record)
                self.cmemory_bank[peer_role] = self.cmemory_bank[peer_role][-32:]

    def get_role_memory_file(self) -> str:
        return os.path.abspath(os.path.join(
            os.path.dirname(self.memory_file),
            "roles",
            f"{self._safe_role_filename()}.json"
        ))

    def get_persistent_memory(self, memory_layout: str = "global"):
        if memory_layout == "role_files":
            return self.get_role_file_memory()

        if not os.path.exists(self.memory_file):
            self.cmemory_bank = {}
            return self.memory_bank

        try:
            with open(self.memory_file, "r", encoding="utf-8") as f:
                all_memory = json.load(f)

            stored_memory = all_memory.get(self.role, {})
            self._load_memory_payload(stored_memory)

            # print("[Memory Load]", self.role, self.memory_bank)

        except Exception as e:
            print(f"[Memory Load Error] {e}")
            self.memory_bank = []
            self.cmemory_bank = {}

        return self.memory_bank

    def get_role_file_memory(self):
        role_memory_file = self.get_role_memory_file()
        if not os.path.exists(role_memory_file):
            self.cmemory_bank = {}
            return self.memory_bank

        try:
            with open(role_memory_file, "r", encoding="utf-8") as f:
                stored_memory = json.load(f)

            self._load_memory_payload(stored_memory)

        except Exception as e:
            print(f"[Role Memory Load Error] role={self.role} file={role_memory_file} error={e}")
            self.memory_bank = []
            self.cmemory_bank = {}

        return self.memory_bank

    def update_memorybank(self, input, Knowledge, persist: bool = False, detect_state_race: bool = False, memory_layout: str = "global", memory_race_probe: bool = False, temperature: Optional[float] = None):
        with detect_role_state_access(self.role, detect_state_race):
            if self.memory_bank is None:
                self.memory_bank = []

            if len(self.memory_bank) == 0:
                self.execute_conclude(input, Knowledge, temperature=temperature)
            else:
                self.execute_conclude(
                    input,
                    self.memory_bank[0],
                    temperature=temperature,
                )

            self._record_cmemory(input)

            if persist:
                if memory_layout == "role_files":
                    if memory_race_probe:
                        self.save_memory_race_probe_unlocked(input)
                    else:
                        self.save_memory_to_role_file_unlocked()
                else:
                    self.save_memory_to_persistent()

    def save_memory_to_persistent(self):
        with _MEMORY_FILE_LOCK:
            os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)

            all_memory = {}

            if os.path.exists(self.memory_file):
                try:
                    with open(self.memory_file, "r", encoding="utf-8") as f:
                        all_memory = json.load(f)
                except Exception as e:
                    print(f"[Memory Load Error] {e}")
                    all_memory = {}

            all_memory[self.role] = self.get_memory_snapshot()

            try:
                with open(self.memory_file, "w", encoding="utf-8") as f:
                    json.dump(all_memory, f, indent=4, ensure_ascii=False)

                # print(f"[Memory Saved] {self.role}")
                # print("[Memory]", all_memory[self.role])

            except Exception as e:
                print(f"[Memory Save Error] {e}")

    def save_memory_to_role_file_unlocked(self):
        role_memory_file = self.get_role_memory_file()
        os.makedirs(os.path.dirname(role_memory_file), exist_ok=True)

        try:
            with open(role_memory_file, "w", encoding="utf-8") as f:
                json.dump(self.get_memory_snapshot(), f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"[Role Memory Save Error] role={self.role} file={role_memory_file} error={e}")

    def save_memory_race_probe_unlocked(self, input):
        role_memory_file = self.get_role_memory_file()
        os.makedirs(os.path.dirname(role_memory_file), exist_ok=True)

        task_text = input.get("task", str(input)) if isinstance(input, dict) else str(input)
        update_record = {
            "update_id": random_short_id(8),
            "role": self.role,
            "node_id": self.id,
            "thread_id": threading.get_ident(),
            "task_preview": task_text[:120],
        }

        try:
            if os.path.exists(role_memory_file):
                with open(role_memory_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            else:
                payload = {}

            if not isinstance(payload, dict) or "updates" not in payload:
                payload = {
                    "role": self.role,
                    "updates": [],
                    "memory": payload if isinstance(payload, dict) else {},
                }

            updates_before = len(payload.get("updates", []))
            update_record["updates_before"] = updates_before
            payload.setdefault("updates", []).append(update_record)
            payload["role"] = self.role
            payload["memory"] = self.get_memory_snapshot()
            payload["last_update_id"] = update_record["update_id"]
            payload["update_count"] = len(payload["updates"])

            with open(role_memory_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=4, ensure_ascii=False)

            print(
                f"[MEMORY RACE PROBE] role={self.role} file={role_memory_file} "
                f"updates_before={updates_before} updates_after={len(payload['updates'])} "
                f"update_id={update_record['update_id']}"
            )
        except Exception as e:
            print(f"[Memory Race Probe Error] role={self.role} file={role_memory_file} error={e}")

    def get_spatial_info(self)->Dict[str,Dict]:
        """ Return a dict that maps id to info. """
        spatial_info = {}
        if self.spatial_predecessors is not None:
            for predecessor in self.spatial_predecessors:
                predecessor_outputs = predecessor.outputs
                if isinstance(predecessor_outputs, list) and len(predecessor_outputs):
                    predecessor_output = predecessor_outputs[-1]
                elif isinstance(predecessor_outputs, list) and len(predecessor_outputs)==0:
                    continue
                else:
                    predecessor_output = predecessor_outputs
                spatial_info[predecessor.id] = {"role":predecessor.role,"output":predecessor_output}

        return spatial_info

    def get_temporal_info(self)->Dict[str,Any]:
        temporal_info = {}
        if self.temporal_predecessors is not None:
            for predecessor in self.temporal_predecessors:
                predecessor_outputs = predecessor.last_memory['outputs']
                if isinstance(predecessor_outputs, list) and len(predecessor_outputs):
                    predecessor_output = predecessor_outputs[-1]
                elif isinstance(predecessor_outputs, list) and len(predecessor_outputs)==0:
                    continue
                else:
                    predecessor_output = predecessor_outputs
                temporal_info[predecessor.id] = {"role":predecessor.role,"output":predecessor_output}

        return temporal_info

    def execute(self, input: Any, **kwargs):
        self.outputs = []
        spatial_info = self.get_spatial_info()
        temporal_info = self.get_temporal_info()
        prompt_input = input
        if isinstance(input, dict):
            prompt_input = dict(input)
            if self.memory_bank:
                prompt_input["memory"] = self.memory_bank[0]
                prompt_input["IMemory"] = self.memory_bank[0]
            prompt_input["CMemory"] = self.cmemory_bank
        elif isinstance(input, str):
            prompt_input = input
            if self.memory_bank:
                prompt_input += f"\n[IMemory]: {self.memory_bank[0]}"
            if self.cmemory_bank:
                prompt_input += f"\n[CMemory]: {self.cmemory_bank}"
        else:
            prompt_input = str(input)
        results = [self._execute(prompt_input, spatial_info, temporal_info, **kwargs)]
        for result in results:
            if not isinstance(result, list):
                result = [result]
            self.outputs.extend(result)
        return self.outputs

    def execute_conclude(self, input: Any, Knowledge, **kwargs):
        result = self._execute_conclude(
            input,
            self.outputs[0] if self.outputs else "",
            Knowledge,
            self.role,
            **kwargs,
        )
        if self.memory_bank is None:
            self.memory_bank = []
        if result is not None:
            self.memory_bank = [result]
        return self.memory_bank

    async def async_execute(self, input:Any, **kwargs):

        self.outputs = []
        spatial_info:Dict[str,Any] = self.get_spatial_info()
        temporal_info:Dict[str,Any] = self.get_temporal_info()
        tasks = [asyncio.create_task(self._async_execute(input, spatial_info, temporal_info, **kwargs))]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        for result in results:
            if not isinstance(result, list):
                result = [result]
            self.outputs.extend(result)
        return self.outputs

    @abstractmethod
    def _execute(self, input:List[Any], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """

    @abstractmethod
    async def _async_execute(self, input:List[Any], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """

    @abstractmethod
    def _process_inputs(self, raw_inputs:List[Any], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """

    @abstractmethod
    def _execute_conclude(self, input:str, output:str, knowledge: dict[str,Any], role:str, **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
