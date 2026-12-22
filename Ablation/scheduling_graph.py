"""Frozen-topology execution and timing for scheduling experiments."""

import time

from PrePrune.graph.vgae_graph import Graph


class SchedulingGraph(Graph):
    frozen_tasks = {}
    scheduling_mode = "dependency"

    def construct_spatial_connection(self, task="", agent_res_name=None, **kwargs):
        row = self.frozen_tasks[task]
        if list(agent_res_name) != row["roles"]:
            raise ValueError("Active roles differ from frozen plan")
        kwargs["fixed_edge_roles"] = row["edges"]
        result = super().construct_spatial_connection(task, agent_res_name, **kwargs)
        actual = sorted((node.role, successor.role)
                        for node in self.nodes.values() if node.role in row["roles"]
                        for successor in node.spatial_successors
                        if successor.role in row["roles"])
        if actual != sorted(tuple(edge) for edge in row["edges"]):
            raise ValueError("Executed graph differs from frozen plan")
        return result

    async def node_run(self, *args, **kwargs):
        events = []
        started = time.perf_counter()
        originals = []
        for node in [*self.nodes.values(), self.decision_node]:
            original = node.execute
            originals.append((node, original))

            def timed_execute(*call_args, _original=original, _node=node, **call_kwargs):
                event = {"role": _node.role,
                         "decision": _node is self.decision_node,
                         "start_s": time.perf_counter() - started}
                try:
                    return _original(*call_args, **call_kwargs)
                finally:
                    event["end_s"] = time.perf_counter() - started
                    events.append(event)

            node.execute = timed_execute
        try:
            return await super().node_run(*args, **kwargs)
        finally:
            for node, original in originals:
                node.execute = original
            self.ablation_trace = {
                "ablation": "scheduling",
                "scheduling_mode": self.scheduling_mode,
                "task_elapsed_s": time.perf_counter() - started,
                "node_timings": events,
            }
