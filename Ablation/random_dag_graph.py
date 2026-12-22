"""Evaluation graph replacing VGAE connections with a matched random DAG."""

from Ablation.random_dag import sample_matched_dag
from PrePrune.graph.vgae_graph import Graph


class RandomMatchedDAGGraph(Graph):
    ablation_seed = 42

    def construct_spatial_connection(
        self, task="", agent_res_name=None, temperature=1.0,
        threshold=None, disabled_edge_roles=None, fixed_edge_roles=None,
        sampling_epsilon=0.0,
    ):
        if threshold is None or fixed_edge_roles is not None or disabled_edge_roles:
            raise ValueError("Random matched DAG requires ordinary threshold evaluation")
        roles = list(agent_res_name or [])
        # This experiment assumes all directed role pairs are eligible.
        # Restricted masks can make a randomly ordered DAG infeasible.
        role_set = set(roles)
        eligible = {
            (self.nodes[source].role, self.nodes[target].role)
            for (source, target), mask in zip(self.potential_spatial_edges, self.spatial_masks)
            if mask != 0 and self.nodes[source].role in role_set
            and self.nodes[target].role in role_set and source != target
        }
        if len(eligible) != len(roles) * (len(roles) - 1):
            raise ValueError("Random matched DAG requires a full directed candidate mask")
        result = super().construct_spatial_connection(
            task, roles, temperature=temperature, threshold=threshold,
            sampling_epsilon=sampling_epsilon,
        )
        nodes = {node.role: node for node in self.nodes.values() if node.role in role_set}
        original_edges = [(role, successor.role) for role, node in nodes.items()
                          for successor in node.spatial_successors
                          if successor.role in role_set]
        edges = sample_matched_dag(roles, len(original_edges), task, self.ablation_seed)
        self.clear_spatial_connection()
        for source, target in edges:
            nodes[source].add_successor(nodes[target], "spatial")
        self.ablation_trace = {
            "ablation": "random_matched_dag",
            "ablation_seed": self.ablation_seed,
            "original_edge_roles": original_edges,
            "random_edge_roles": edges,
            "original_edge_count": len(original_edges),
            "edge_prob_matrix_source": "original_vgae_before_random_replacement",
        }
        print(f"[A6 RandomMatchedDAG] seed={self.ablation_seed} "
              f"original_edges={len(original_edges)} random_edges={len(edges)}")
        # Retain the VGAE probability matrix for diagnostics; executed_edges
        # in the trace records the actual random graph.
        return result
