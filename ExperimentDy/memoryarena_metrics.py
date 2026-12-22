"""MemoryArena usage collection and evaluation summaries (no prompt logging)."""

from contextlib import contextmanager
from contextvars import ContextVar
from collections import defaultdict
from time import perf_counter

_events = ContextVar("memoryarena_usage", default=None)


@contextmanager
def capture_usage():
    events = []
    token = _events.set(events)
    try:
        yield events
    finally:
        _events.reset(token)


def record_usage(response, model, category="agent", failed=False):
    events = _events.get()
    if events is None:
        return
    usage = getattr(response, "usage", None)
    def field(name):
        return usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    incoming = field("input_tokens")
    if incoming is None:
        incoming = field("prompt_tokens")
    outgoing = field("output_tokens")
    if outgoing is None:
        outgoing = field("completion_tokens")
    if category == "search_embedding" and incoming is not None:
        outgoing = 0
    events.append({"model": model, "category": category,
                   "input_tokens": incoming, "output_tokens": outgoing,
                   "source": "api" if incoming is not None and outgoing is not None else "missing",
                   "failed": failed})


def instrument_resource(resource, category):
    """Wrap only this client's synchronous create method, preserving its response."""
    create = resource.create
    def measured(*args, **kwargs):
        try:
            response = create(*args, **kwargs)
        except Exception:
            record_usage(None, kwargs.get("model"), category, failed=True)
            raise
        record_usage(response, kwargs.get("model"), category)
        return response
    resource.create = measured


def usage_totals(events):
    known_input = sum(e.get("input_tokens") or 0 for e in events)
    known_output = sum(e.get("output_tokens") or 0 for e in events)
    missing = sum(e["source"] != "api" for e in events)
    return {"recorded_calls": len(events), "missing_usage_calls": missing,
            "known_input_tokens": known_input, "known_output_tokens": known_output,
            "known_total_tokens": known_input + known_output,
            "total_tokens": None if missing else known_input + known_output}


def print_evaluation_summary(summary):
    mode = "无记忆" if summary["ablate_memory"] else "带记忆"
    status = "最终结果" if summary["complete"] else "阶段结果（已完成部分）"
    print(f"\n[{status}] {mode} | 已完成 {summary['completed_group_records']} 组", flush=True)
    rows = [(name, value, value["metric"] == "accuracy")
            for name, value in summary["subsets"].items()]
    rows.append(("总体", summary["overall"],
                 all(v["metric"] == "accuracy" for v in summary["subsets"].values())))
    for name, value, accuracy in rows:
        rate = value["success_rate"]
        rate_text = f"{rate:.2%}" if rate is not None else "不可用"
        label = "正确率" if accuracy else "成功率"
        usage = value["usage"]
        complete_usage = (usage["total_tokens"] is not None
                          and value["environment_usage_complete"]
                          and value["usage_instrumented_sessions"] == value["sessions"])
        token_label = "Token" if complete_usage else "已知 Token（统计不完整）"
        average = value["mean_session_seconds"]
        time_text = f"{average:.1f} 秒" if average is not None else "不可用"
        reward = value["mean_reward"]
        reward_text = f"{reward:.4f}" if reward is not None else "不可用"
        print(f"  {name}: {value['sessions']} 题 | {label} {rate_text} | "
              f"平均奖励 {reward_text} | {token_label} {usage['known_total_tokens']:,} | "
              f"平均每题 {time_text}", flush=True)
    print(f"  本次累计耗时：{summary['elapsed_seconds'] / 60:.2f} 分钟\n", flush=True)


def summarize(records, elapsed_seconds, complete):
    buckets = defaultdict(list)
    for record in records:
        for sessions in record["samples"]:
            buckets[record["subset"]].append(sessions)
    def aggregate(groups):
        sessions = [s for group in groups for s in group]
        n = len(sessions)
        events = [e for s in sessions for e in s.get("usage", [])]
        success = [s.get("success") for s in sessions]
        known_success = [v for v in success if v is not None]
        phases = {}
        for category in sorted({e["category"] for e in events}):
            phases[category] = usage_totals([e for e in events if e["category"] == category])
        timed = [s for s in sessions if "elapsed_seconds" in s]
        return {"trajectories": len(groups), "sessions": n,
                "mean_reward": sum(s["reward"] for s in sessions) / n if n else None,
                "group_mean_reward": sum(sum(s["reward"] for s in g) / len(g) for g in groups) / len(groups) if groups else None,
                "success_rate": sum(known_success) / n if n and len(known_success) == n else None,
                "success_observed_sessions": len(known_success),
                "mean_session_seconds": sum(s["elapsed_seconds"] for s in timed) / len(timed) if timed else None,
                "phase_seconds": {k: sum(s.get("timing", {}).get(k, 0) for s in sessions)
                                  for k in ("environment", "agent", "memory")},
                "usage": usage_totals(events), "usage_by_category": phases,
                "environment_usage_complete": all(s.get("environment_usage_available", False) for s in sessions),
                "usage_instrumented_sessions": sum("usage" in s for s in sessions)}
    subsets = {k: aggregate(v) for k, v in buckets.items()}
    for name, value in subsets.items():
        value["metric"] = "accuracy" if name in ("formal_reasoning_math", "formal_reasoning_phys", "progressive_search") else "success_rate"
    return {"complete": complete, "elapsed_seconds": elapsed_seconds,
            "completed_group_records": len(records), "subsets": subsets,
            "overall": aggregate([g for groups in buckets.values() for g in groups]),
            "subset_macro_group_mean_reward": sum(v["group_mean_reward"] for v in subsets.values()) / len(subsets) if subsets else None,
            "notes": "Elapsed time covers the run loop, including selection, memory and environment calls; excludes model/server startup. API usage excludes unavailable usage and invisible SDK retries. Shopping reward is continuous, not accuracy."}
