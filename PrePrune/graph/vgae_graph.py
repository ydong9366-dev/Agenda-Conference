from abc import ABC
import copy
from typing import List, Optional, Dict, Any

import numpy as np
import torch
import asyncio

from PrePrune.agents.agent_registry import AgentRegistry
from PrePrune.gnn.vgae import VGAE
from PrePrune.graph.node import Node, get_state_race_count, detect_role_state_access
from PrePrune.llm.profile_embedding import get_sentence_embedding
from PrePrune.prompt.prompt_set_registry import PromptSetRegistry
from PrePrune.utils.graph_ops import dense_to_sparse
from PrePrune.utils.id_utils import random_short_id
from PrePrune.utils.memory_features import (
    MEMORY_SUMMARY_DIM,
    memory_bank_to_feature_vector,
)


class Graph(ABC):
    def __init__(
        self,
        domain: str,
        llm_name: Optional[str],
        agent_names: List[str],
        decision_method: str,
        optimized_spatial: bool = False,
        initial_spatial_probability: float = 0.5,
        fixed_spatial_masks: List[List[int]] = None,
        optimized_temporal: bool = False,
        initial_temporal_probability: float = 0.5,
        fixed_temporal_masks: List[List[int]] = None,
        node_kwargs: List[Dict] = None,
        memory_scope: str = "none",
        memory_layout: str = "global",
        memory_race_probe: bool = False,
        detect_state_race: bool = False,
    ):

        if fixed_spatial_masks is None:
            fixed_spatial_masks = [
                [1 if i != j else 0 for j in range(len(agent_names))]
                for i in range(len(agent_names))
            ]

        if fixed_temporal_masks is None:
            fixed_temporal_masks = [
                [1 for _ in range(len(agent_names))]
                for _ in range(len(agent_names))
            ]

        fixed_spatial_masks = torch.tensor(fixed_spatial_masks).view(-1)
        fixed_temporal_masks = torch.tensor(fixed_temporal_masks).view(-1)

        self.id = random_short_id(4)
        self.domain = domain
        self.llm_name = llm_name
        self.agent_names = agent_names
        self.optimized_spatial = optimized_spatial
        self.optimized_temporal = optimized_temporal
        self.memory_scope = memory_scope
        self.memory_layout = memory_layout
        self.memory_race_probe = memory_race_probe
        self.detect_state_race = detect_state_race
        if self.memory_scope not in {"none", "session", "persistent"}:
            raise ValueError(f"Unknown memory_scope: {self.memory_scope}")
        if self.memory_layout not in {"global", "role_files"}:
            raise ValueError(f"Unknown memory_layout: {self.memory_layout}")

        self.decision_node = AgentRegistry.get(
            decision_method,
            **{"domain": self.domain, "llm_name": self.llm_name},
        )

        self.nodes: Dict[str, Node] = {}
        self.potential_spatial_edges = []
        self.potential_temporal_edges = []

        self.node_kwargs = (
            node_kwargs if node_kwargs is not None else [{} for _ in agent_names]
        )

        self.init_nodes()
        self.init_potential_edges()
        self.init_memory()

        self.prompt_set = PromptSetRegistry.get(domain)
        self.node_format_json = self.prompt_set.get_conclude_knowledge_format()

        self.role_adj_matrix = self.construct_adj_matrix()
        self.features = self.construct_features()
        self.node_memory_feature_dim = 0 if self.memory_scope == "none" else MEMORY_SUMMARY_DIM
        self.edge_memory_feature_dim = 0 if self.memory_scope == "none" else MEMORY_SUMMARY_DIM
        self.node_feature_dim = self.features.size(1) * 2 + 1 + self.node_memory_feature_dim
        self.edge_feature_dim = self.node_feature_dim * 2 + self.edge_memory_feature_dim
        self.last_prob_matrix = None
        self.last_mean_prob_matrix = None

        # VGAE replacing GCN+MLP
        self.vgae = VGAE(
            in_channels=self.node_feature_dim,
            hidden_channels=128,
            latent_dim=64,
            edge_feature_dim=self.edge_feature_dim,
        )

        self.kl_loss = torch.tensor(0.0)

        init_spatial_logit = (
            torch.log(
                torch.tensor(
                    initial_spatial_probability / (1 - initial_spatial_probability)
                )
            )
            if optimized_spatial
            else 10.0
        )

        # Runtime logits are produced by VGAE.  Keep this tensor as a plain
        # attribute so generate_spatial_logits() can replace it without
        # detaching the decoder output from the computation graph.
        self.spatial_logits = torch.ones(
            len(self.potential_spatial_edges)
        ) * init_spatial_logit
        self.spatial_logits.requires_grad_(optimized_spatial)

        self.spatial_masks = torch.nn.Parameter(
            fixed_spatial_masks,
            requires_grad=False,
        )

        init_temporal_logit = (
            torch.log(
                torch.tensor(
                    initial_temporal_probability / (1 - initial_temporal_probability)
                )
            )
            if optimized_temporal
            else 10.0
        )

        self.temporal_logits = torch.nn.Parameter(
            torch.ones(len(self.potential_temporal_edges)) * init_temporal_logit,
            requires_grad=optimized_temporal,
        )

        self.temporal_masks = torch.nn.Parameter(
            fixed_temporal_masks,
            requires_grad=False,
        )
    ###
    # 构建“角色邻接矩阵”。它读取预设的角色关系（PromptSet）
    # 将智能体的角色映射到矩阵中，生成一个稀疏图边缘索引（Edge Index）。
    ###
    def construct_adj_matrix(self):
        role_connect = self.prompt_set.get_role_connection()
        num_nodes = self.num_nodes
        role_adj = torch.zeros((num_nodes, num_nodes))
        role_2_id = {}

        for edge in role_connect:
            in_role, out_role = edge
            role_2_id.setdefault(in_role, [])
            role_2_id.setdefault(out_role, [])

        for i, node_id in enumerate(self.nodes):
            role = self.nodes[node_id].role
            if role in role_2_id:
                role_2_id[role].append(i)

        for edge in role_connect:
            in_role, out_role = edge
            for in_id in role_2_id[in_role]:
                for out_id in role_2_id[out_role]:
                    role_adj[in_id][out_id] = 1

        edge_index, _ = dense_to_sparse(role_adj)
        return edge_index

    def construct_features(self):
        features = []
        for node_id in self.nodes:
            role = self.nodes[node_id].role
            profile = self.prompt_set.get_description(role)
            feature = get_sentence_embedding(profile)
            features.append(feature)
        return torch.tensor(np.array(features), dtype=torch.float32)

    def construct_agent_score_feature(
        self,
        agent_res_name: Optional[List[str]] = None,
        agent_scores: Optional[List[float]] = None,
    ):
        score_by_role = {}
        if agent_res_name and agent_scores:
            for role, score in zip(agent_res_name, agent_scores):
                try:
                    score_value = float(score)
                except (TypeError, ValueError):
                    score_value = 0.0
                score_by_role[role] = max(score_by_role.get(role, 0.0), score_value)

        score_feature = [
            score_by_role.get(self.nodes[node_id].role, 0.0)
            for node_id in self.nodes
        ]
        return torch.tensor(score_feature, dtype=torch.float32).unsqueeze(1)

    def construct_imemory_summary_feature(self):
        if self.node_memory_feature_dim == 0:
            return None

        memory_feature = []
        for node_id in self.nodes:
            node = self.nodes[node_id]
            memory_feature.append(memory_bank_to_feature_vector(node.memory_bank))

        return torch.tensor(memory_feature, dtype=torch.float32)

    def construct_memory_summary_feature(self):
        return self.construct_imemory_summary_feature()

    def construct_cmemory_summary_feature(self, source_index: int, target_index: int):
        if self.edge_memory_feature_dim == 0:
            return torch.zeros(0, dtype=torch.float32)

        source_node_id = list(self.nodes.keys())[source_index]
        target_node_id = list(self.nodes.keys())[target_index]
        source_node = self.nodes[source_node_id]
        target_node = self.nodes[target_node_id]

        cmemory = target_node.get_cmemory_for_peer(source_node.role)
        return torch.tensor(
            memory_bank_to_feature_vector(cmemory),
            dtype=torch.float32,
        )

    def construct_new_feature(
        self,
        query,
        agent_res_name: Optional[List[str]] = None,
        agent_scores: Optional[List[float]] = None,
    ):
        query_embedding = torch.tensor(
            get_sentence_embedding(query),
            dtype=torch.float32,
        )
        query_embedding = query_embedding.unsqueeze(0).repeat((self.num_nodes, 1))
        score_feature = self.construct_agent_score_feature(agent_res_name, agent_scores)
        feature_parts = [self.features, query_embedding, score_feature]
        imemory_feature = self.construct_imemory_summary_feature()
        if imemory_feature is not None:
            feature_parts.append(imemory_feature)
        return torch.cat(feature_parts, dim=1)

    def construct_pairwise_feature(self, node_feature: torch.Tensor):
        pairwise_feature = []
        node_ids = list(self.nodes.keys())
        for i, source_node_id in enumerate(node_ids):
            source_row = []
            source_node = self.nodes[source_node_id]
            for j, target_node_id in enumerate(node_ids):
                target_node = self.nodes[target_node_id]
                if self.edge_memory_feature_dim == 0:
                    cmemory_feature = torch.zeros(0, dtype=torch.float32)
                else:
                    # For i -> j, collaboration is recorded by receiver j
                    # under the predecessor role i.
                    cmemory = target_node.get_cmemory_for_peer(source_node.role)
                    cmemory_feature = torch.tensor(
                        memory_bank_to_feature_vector(cmemory),
                        dtype=torch.float32,
                    )
                source_row.append(
                    torch.cat(
                        [node_feature[i], node_feature[j], cmemory_feature],
                        dim=0,
                    )
                )
            pairwise_feature.append(torch.stack(source_row, dim=0))
        return torch.stack(pairwise_feature, dim=0)

    # 推断和预测所有智能体之间建立连接的概率
    def generate_spatial_logits(
        self,
        task: str,
        agent_res_name: Optional[List[str]] = None,
        agent_scores: Optional[List[float]] = None,
    ):

        new_feature = self.construct_new_feature(task, agent_res_name, agent_scores)
        # mu 和 logstd：变分自编码器不直接输出固定的向量，而是输出一个多维正态分布的均值（mu）和对数标准差（$\log\sigma$）
        # z：从上述分布中采样得到的潜在特征向量（Latent Representation）。这是每个智能体在低维空间的抽象表示。
        active_role_set = {role.lower() for role in (agent_res_name or [])}
        active_indices = [
            index
            for index, node in enumerate(self.nodes.values())
            if node.role.lower() in active_role_set
        ]
        if not active_indices:
            self.last_prob_matrix = new_feature.new_zeros(
                (self.num_nodes, self.num_nodes)
            )
            self.last_mean_prob_matrix = self.last_prob_matrix
            self.kl_loss = new_feature.new_tensor(0.0)
            self.spatial_logits = probability_to_logits(
                torch.flatten(self.last_prob_matrix)
            )
            return self.last_prob_matrix

        # The paper encodes the selected sub-team on a complete initial graph.
        # This lets GAT learn a task-conditioned relation even when the prompt
        # set has no hand-written role edge for the pair.
        active_feature = new_feature[active_indices]
        active_count = len(active_indices)
        if active_count > 1:
            local_indices = torch.arange(active_count, device=active_feature.device)
            source = local_indices.repeat_interleave(active_count)
            target = local_indices.repeat(active_count)
            keep = source != target
            active_edge_index = torch.stack((source[keep], target[keep]))
        else:
            active_edge_index = torch.empty(
                (2, 0), dtype=torch.long, device=active_feature.device
            )

        pairwise_feature = self.construct_pairwise_feature(new_feature)
        pairwise_feature = pairwise_feature[active_indices][:, active_indices]
        z, mu, logstd = self.vgae.encode(
            active_feature,
            active_edge_index,
            # Sample during training for VGAE exploration; use the posterior
            # mean during evaluation for reproducible topology generation.
            sample=self.vgae.training,
        )

        # There is no explicit task node in this graph. Build a task context
        # from the selected agents instead of treating the last agent as one.
        task_z = z.mean(dim=0)

        # 得到预测矩阵
        prob_matrix = self.vgae.decode(
            z,
            task_z=task_z,
            edge_features=pairwise_feature,
        )
        mean_prob_matrix = self.vgae.decode(
            mu,
            task_z=mu.mean(dim=0),
            edge_features=pairwise_feature,
        )

        # Keep the public matrix in the global node order used by the runtime
        # edge list, while decoding only the selected sub-team.
        full_prob_matrix = new_feature.new_zeros((self.num_nodes, self.num_nodes))
        full_mean_prob_matrix = new_feature.new_zeros(
            (self.num_nodes, self.num_nodes)
        )
        for local_i, global_i in enumerate(active_indices):
            for local_j, global_j in enumerate(active_indices):
                full_prob_matrix[global_i, global_j] = prob_matrix[local_i, local_j]
                full_mean_prob_matrix[global_i, global_j] = mean_prob_matrix[
                    local_i, local_j
                ]
        self.last_prob_matrix = full_prob_matrix
        self.last_mean_prob_matrix = full_mean_prob_matrix

        self.kl_loss = self.vgae.kl_loss(mu, logstd)

        # Do not wrap this tensor in nn.Parameter: that would sever the
        # decoder-to-loss gradient needed by VGAE training.
        self.spatial_logits = probability_to_logits(
            torch.flatten(full_prob_matrix)
        )
        
        return full_prob_matrix

    @property
    def num_nodes(self):
        return len(self.nodes)

    def add_node(self, node: Node):
        node_id = node.id if node.id is not None else random_short_id(4)
        while node_id in self.nodes:
            node_id = random_short_id(4)
        node.id = node_id
        self.nodes[node_id] = node
        return node

    def find_node(self, node_id: str):
        return self.nodes[node_id]

    def init_nodes(self):
        for agent_name, kwargs in zip(self.agent_names, self.node_kwargs):
            if agent_name in AgentRegistry.registry:
                kwargs["domain"] = self.domain
                kwargs["llm_name"] = self.llm_name
                agent_instance = AgentRegistry.get(agent_name, **kwargs)
                self.add_node(agent_instance)

    def init_memory(self):
        if self.memory_scope == "none":
            print("Memory disabled.")
            return

        print(f"Memory Initialization... scope={self.memory_scope}, layout={self.memory_layout}")
        if self.memory_scope == "persistent":
            for node_id in self.nodes:
                self.nodes[node_id].get_persistent_memory(self.memory_layout)
        print("Memory Initialization Done...")

    def init_potential_edges(self):
        for node1_id in self.nodes:
            for node2_id in self.nodes:
                self.potential_spatial_edges.append([node1_id, node2_id])
                self.potential_temporal_edges.append([node1_id, node2_id])

    def clear_spatial_connection(self):
        for node_id in self.nodes:
            self.nodes[node_id].spatial_predecessors = []
            self.nodes[node_id].spatial_successors = []

    def check_cycle(self, new_node, target_nodes):
        if new_node in target_nodes:
            return True
        for successor in new_node.spatial_successors:
            if self.check_cycle(successor, target_nodes):
                return True
        return False

    def construct_spatial_connection(
        self,
        task: str = "",
        agent_res_name: list = None,
        temperature: float = 1.0,
        threshold: float = None,
        disabled_edge_roles: Optional[List[List[str]]] = None,
        fixed_edge_roles: Optional[List[List[str]]] = None,
        sampling_epsilon: float = 0.0,
    ):
        if agent_res_name is None:
            agent_res_name = []
        disabled_edge_roles = {
            (str(pair[0]).lower(), str(pair[1]).lower())
            for pair in (disabled_edge_roles or [])
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }
        fixed_topology = fixed_edge_roles is not None
        fixed_edge_roles = {
            (str(pair[0]).lower(), str(pair[1]).lower())
            for pair in (fixed_edge_roles or [])
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }

        self.clear_spatial_connection()
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_spatial)]

        if not agent_res_name:
            return torch.sum(torch.stack(log_probs)), np.zeros((0, 0))

        if not 0.0 <= sampling_epsilon < 1.0:
            raise ValueError("sampling_epsilon must be in [0, 1)")

        # 确定任务名单
        role_to_idx = {
            role.lower(): idx for idx, role in enumerate(agent_res_name)
        }

        edge_weight = np.zeros(
            (len(agent_res_name), len(agent_res_name)),
            dtype=float,
        )
        candidate_edges = []

        for potential_connection, edge_logit, edge_mask in zip(
            self.potential_spatial_edges,
            self.spatial_logits,
            self.spatial_masks,
        ):
            out_node = self.find_node(potential_connection[0])
            in_node = self.find_node(potential_connection[1])
            out_role = out_node.role.lower()
            in_role = in_node.role.lower()

            # 如果这根线的起点或终点不在当前任务名单里，直接丢弃
            if out_role not in role_to_idx or in_role not in role_to_idx:
                continue

            if (out_role, in_role) in disabled_edge_roles:
                continue

            # 如果这根线违反了预设的领域物理规则（也就是我们最早初始化的 spatial_masks），不准连。
            if edge_mask == 0:
                continue

            # 智能体不能把信息传给自己（禁止自环）。
            if out_node == in_node:
                continue

            if self.check_cycle(in_node, {out_node}):
                continue

            edge_prob = torch.sigmoid(edge_logit / temperature)
            raw_prob = float(edge_prob.detach().cpu().item())

            edge_weight[
                role_to_idx[out_role],
                role_to_idx[in_role],
            ] = raw_prob
            candidate_edges.append(
                (raw_prob, edge_prob, out_node, in_node, out_role, in_role)
            )

            # Training needs stochastic exploration. Evaluation passes a
            # threshold and remains deterministic; training passes no
            # threshold and uses an epsilon-smoothed Bernoulli probability.
            sample_edge_prob = edge_prob
            if threshold is None and sampling_epsilon > 0.0:
                sample_edge_prob = (
                    sampling_epsilon
                    + (1.0 - sampling_epsilon) * edge_prob
                )

            if fixed_topology:
                edge_selected = (out_role, in_role) in fixed_edge_roles
            elif threshold is not None:
                # Treat the threshold as inclusive so a calibrated 0.5 edge
                # is not discarded solely because of floating-point ties.
                edge_selected = raw_prob >= threshold
            else:
                sample_prob = float(sample_edge_prob.detach().cpu().item())
                edge_selected = torch.rand(1).item() < sample_prob

            if edge_selected:
                out_node.add_successor(in_node, "spatial")
                log_probs.append(torch.log(sample_edge_prob.clamp(min=1e-9)))
            else:
                log_probs.append(
                    torch.log((1 - sample_edge_prob).clamp(min=1e-9))
                )

        if len(log_probs) == 0:
            log_probs = [torch.tensor(0.0, requires_grad=self.optimized_spatial)]

        return torch.sum(torch.stack(log_probs)), edge_weight

    def connect_decision_node(self, active_nodes=None):
        self.decision_node.spatial_predecessors = []
        node_ids = active_nodes if active_nodes is not None else self.nodes.keys()
        for node_id in node_ids:
            self.nodes[node_id].add_successor(self.decision_node)

    def update_memory(self):
        for _, node in self.nodes.items():
            node.update_memory()

    def export_memory_state(self) -> Dict[str, Dict[str, Any]]:
        return {
            node.role: copy.deepcopy(node.get_memory_snapshot())
            for node in self.nodes.values()
        }

    def import_memory_state(self, memory_state: Dict[str, Dict[str, Any]]) -> None:
        if not isinstance(memory_state, dict):
            raise ValueError("memory_state must be a role-to-memory mapping")
        for node in self.nodes.values():
            if node.role in memory_state:
                node._load_memory_payload(copy.deepcopy(memory_state[node.role]))

    def compute_total_loss(self, reward, log_probs, beta=0.01):
        policy_loss = -reward * log_probs
        return policy_loss + beta * self.kl_loss

    async def node_arun(
        self,
        input: Dict[str, str],
        agent_res_name: List[str],
        num_rounds: int = 3,
        max_tries: int = 3,
        threshold: float = 0.5,  # Per Section 3.3.2: structural density threshold δ
        agent_scores: Optional[List[float]] = None,
        disabled_edge_roles: Optional[List[List[str]]] = None,
    ):
        log_probs = 0

        self.generate_spatial_logits(input["task"], agent_res_name, agent_scores)

        active_nodes = {
            node_id
            for node_id, node in self.nodes.items()
            if node.role in agent_res_name
        }

        for _ in range(num_rounds):
            res_prob, edge_weight = self.construct_spatial_connection(
                input["task"],
                agent_res_name,
                threshold=threshold,
                disabled_edge_roles=disabled_edge_roles,
            )

            log_probs += res_prob

            in_degree = {}
            for node_id in active_nodes:
                node = self.nodes[node_id]
                in_degree[node_id] = sum(
                    1
                    for pred in node.spatial_predecessors
                    if pred.id in active_nodes
                )

            queue = [
                node_id for node_id, deg in in_degree.items() if deg == 0
            ]

            while queue:
                current_node_id = queue.pop(0)

                tries = 0
                while tries < max_tries:
                    try:
                        with detect_role_state_access(self.nodes[current_node_id].role, self.detect_state_race):
                            await self.nodes[current_node_id].async_execute(input)
                        break
                    except Exception:
                        tries += 1

                for successor in self.nodes[current_node_id].spatial_successors:
                    if successor.id not in active_nodes:
                        continue
                    in_degree[successor.id] -= 1
                    if in_degree[successor.id] == 0:
                        queue.append(successor.id)

                if self.memory_scope != "none":
                    self.nodes[current_node_id].update_memorybank(
                        input["task"],
                        self.node_format_json[
                            self.nodes[current_node_id].role
                        ],
                        persist=self.memory_scope == "persistent",
                        detect_state_race=self.detect_state_race,
                        memory_layout=self.memory_layout,
                        memory_race_probe=self.memory_race_probe,
                    )

            self.update_memory()

        self.connect_decision_node(active_nodes)
        await self.decision_node.async_execute(input)

        final_answers = self.decision_node.outputs
        if not final_answers:
            final_answers = ["No answer of the decision node"]

        return final_answers, log_probs, edge_weight


    async def node_run(
            self,
            input: Dict[str, str],
            agent_res_name: List[str],
            num_rounds: int = 1,
            max_tries: int = 3,
            threshold: float = 0.5,  # Per Section 3.3.2: structural density threshold δ
            agent_scores: Optional[List[float]] = None,
            disabled_edge_roles: Optional[List[List[str]]] = None,
            fixed_edge_roles: Optional[List[List[str]]] = None,
            sampling_epsilon: float = 0.0,
            update_memory: bool = True,
            llm_temperature: Optional[float] = None,
            llm_semaphore: Optional[asyncio.Semaphore] = None,
    ):
        self.last_execution_failures = []
        log_probs = 0.0
        edge_weight = np.zeros((0, 0))

        available_roles = {node.role for node in self.nodes.values()}
        requested_roles = list(dict.fromkeys(agent_res_name))
        requested_role_set = set(requested_roles)
        missing_roles = sorted(requested_role_set - available_roles)
        active_nodes = {
            node_id for node_id, node in self.nodes.items() if node.role in requested_role_set
        }
        active_roles = sorted({self.nodes[node_id].role for node_id in active_nodes})

        print(f"[GRAPH ACTIVE ROLES] requested={requested_roles}")
        print(f"[GRAPH ACTIVE ROLES] active={active_roles}")
        if missing_roles:
            print(f"[GRAPH WARNING] selected roles missing from graph: {missing_roles}")

        if len(active_nodes) == 0:
            return ["No active nodes"], log_probs, edge_weight

        self.generate_spatial_logits(input["task"], agent_res_name, agent_scores)

        async def run_blocking_llm(callable_, *args, **kwargs):
            if llm_semaphore is not None:
                await llm_semaphore.acquire()
            worker = asyncio.create_task(asyncio.to_thread(callable_, *args, **kwargs))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Cancelling an await cannot stop a synchronous HTTP request.
                # Keep its slot occupied until the worker actually exits.
                await asyncio.gather(worker, return_exceptions=True)
                raise
            finally:
                if llm_semaphore is not None:
                    llm_semaphore.release()

        for _ in range(num_rounds):
            res_prob, edge_weight = self.construct_spatial_connection(
                input["task"],
                requested_roles,
                threshold=threshold,
                disabled_edge_roles=disabled_edge_roles,
                fixed_edge_roles=fixed_edge_roles,
                sampling_epsilon=sampling_epsilon,
            )
            actual_edge_count = sum(
                1
                for node_id in active_nodes
                for successor in self.nodes[node_id].spatial_successors
                if successor.id in active_nodes
            )
            print(
                f"[GRAPH TOPOLOGY] active_nodes={len(active_nodes)} "
                f"candidate_edge_count={int(np.count_nonzero(edge_weight))} "
                f"actual_edge_count={actual_edge_count}"
            )
            log_probs += res_prob

            in_degree = {
                node_id: sum(1 for pred in self.nodes[node_id].spatial_predecessors if pred.id in active_nodes)
                for node_id in active_nodes
            }

            async def process_node(node_id):
                node = self.nodes[node_id]
                if node is None: return node_id

                tries = 0
                success = False
                while tries < max_tries:
                    try:
                        def execute_node():
                            with detect_role_state_access(
                                node.role, self.detect_state_race
                            ):
                                return node.execute(
                                    input,
                                    temperature=llm_temperature,
                                )

                        await run_blocking_llm(execute_node)
                        success = True
                        break
                    except Exception as e:
                        print(f"[ERROR] Node {node_id} failed: {e}")
                        tries += 1
                        # DeepSeek already retries transient API errors in its backend.
                        if self.llm_name.lower().startswith("deepseek"):
                            raise

                if (not success or not node.outputs
                        or any(output is None or not str(output).strip() or output == "None"
                               for output in node.outputs)
                        or getattr(node, "last_execution_failed", False)):
                    self.last_execution_failures.append(node.role)
                    print(f"[WARNING] Node {node_id} produced empty output")
                else:
                    if update_memory and self.memory_scope != "none":
                        update_kwargs = {
                            "persist": self.memory_scope == "persistent",
                            "detect_state_race": self.detect_state_race,
                            "memory_layout": self.memory_layout,
                            "memory_race_probe": self.memory_race_probe,
                            "temperature": llm_temperature,
                        }
                        if self.memory_race_probe:
                            await asyncio.to_thread(
                                node.update_memorybank,
                                input["task"],
                                self.node_format_json.get(node.role, {}),
                                **update_kwargs,
                            )
                        else:
                            node.update_memorybank(
                                input["task"],
                                self.node_format_json.get(node.role, {}),
                                **update_kwargs,
                            )

                return node_id

            # Preserve layer ordering for memory writes; read-only execution
            # can release successors as soon as all their predecessors finish.
            wait_mode = (asyncio.ALL_COMPLETED
                         if update_memory and self.memory_scope != "none"
                         else asyncio.FIRST_COMPLETED)
            scheduling_mode = getattr(self, "scheduling_mode", "default")
            if scheduling_mode == "layered":
                wait_mode = asyncio.ALL_COMPLETED
            elif scheduling_mode == "dependency":
                wait_mode = asyncio.FIRST_COMPLETED
            # The ablation uses a local semaphore to serialize node work
            # without changing the shared API concurrency limit.
            if scheduling_mode == "serial":
                original_process_node = process_node
                serial_semaphore = asyncio.Semaphore(1)

                async def process_node(node_id):
                    async with serial_semaphore:
                        return await original_process_node(node_id)

            pending = {asyncio.create_task(process_node(node_id))
                       for node_id, degree in in_degree.items() if degree == 0}
            try:
                while pending:
                    finished, _ = await asyncio.wait(pending, return_when=wait_mode)
                    for job in finished:
                        pending.remove(job)
                        completed_id = job.result()
                        for successor in self.nodes[completed_id].spatial_successors:
                            if successor.id not in active_nodes:
                                continue
                            in_degree[successor.id] -= 1
                            if in_degree[successor.id] == 0:
                                pending.add(asyncio.create_task(process_node(successor.id)))
            finally:
                for job in pending:
                    job.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                            
            self.update_memory()

        self.connect_decision_node(active_nodes)

        await run_blocking_llm(
            self.decision_node.execute,
            input,
            temperature=llm_temperature,
        )
        
        final_answers = self.decision_node.outputs
        if not final_answers or any(
            answer is None or not str(answer).strip() or answer == "None"
            for answer in final_answers
        ):
            self.last_execution_failures.append("decision_node")
        if not final_answers:
            final_answers = ["No answer of the decision node"]

        return final_answers, log_probs, edge_weight

    def get_state_race_count(self):
        return get_state_race_count()

    def graph_update_memory(self):
        if self.memory_scope == "persistent":
            for node_id in self.nodes:
                if self.memory_layout == "role_files":
                    if self.memory_race_probe:
                        self.nodes[node_id].save_memory_race_probe_unlocked({"task": "graph_update_memory"})
                    else:
                        self.nodes[node_id].save_memory_to_role_file_unlocked()
                else:
                    self.nodes[node_id].save_memory_to_persistent()


def min_max_norm(tensor: torch.Tensor):
    if tensor.numel() == 0:
        return tensor

    min_val = tensor.min()
    max_val = tensor.max()
    if torch.isclose(max_val, min_val):
        return torch.zeros_like(tensor)
    normalized = (tensor - min_val) / (max_val - min_val + 1e-9)
    return normalized * 2 - 1


def probability_to_logits(tensor: torch.Tensor):
    if tensor.numel() == 0:
        return tensor

    clipped = tensor.clamp(min=1e-4, max=1 - 1e-4)
    return torch.logit(clipped)
