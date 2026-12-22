"""Inspect directed features and gradients without training or LLM execution."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--question-id", required=True, type=int)
    parser.add_argument("--source-role", required=True)
    parser.add_argument("--target-role", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new report path")

    import torch
    import torch.nn.functional as F
    import ExperimentDy.collect_mmlupro_communication  # Register agents and prompts.
    from ExperimentDy.train_mmlu_vgae import _load_checkpoint
    from PrePrune.graph.vgae_graph import Graph

    cache = json.loads(args.cache.read_text(encoding="utf-8"))
    config = cache["config"]
    if config["memory"] != "none":
        raise ValueError("This diagnostic checks memory-free directed features")
    task = cache["tasks"][str(args.question_id)]
    graph = Graph(domain="mmlupro", llm_name=config["llm_name"],
                  agent_names=["AnalyzeAgent"] * len(config["role_order"]),
                  decision_method="FinalRefer", optimized_spatial=True,
                  node_kwargs=[{"role": role} for role in config["role_order"]],
                  memory_scope="none", memory_layout="global")
    graph.data_manifest_hash = config["manifest"]
    checkpoint = _load_checkpoint(graph, str(args.checkpoint))
    graph.vgae.eval()
    roles = [node.role for node in graph.nodes.values()]
    active = [role for role in roles if role in task["roles"]]
    i, j = active.index(args.source_role), active.index(args.target_role)
    gi, gj = roles.index(args.source_role), roles.index(args.target_role)
    features = graph.construct_new_feature(task["task"], task["roles"], task["scores"])
    pairwise = graph.construct_pairwise_feature(features)
    width = features.shape[1]
    captured = []
    handle = graph.vgae.decoder[0].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
    try:
        graph.generate_spatial_logits(task["task"], task["roles"], task["scores"])
    finally:
        handle.remove()
    inputs = captured[-1]  # The second decode is the posterior-mean branch.
    latent = graph.vgae.encoder.mu_proj.out_features
    probability = graph.last_mean_prob_matrix
    forward, reverse = probability[gi, gj], probability[gj, gi]
    pair_loss = (F.binary_cross_entropy(forward, forward.new_tensor(1.0))
                 + F.binary_cross_entropy(reverse, reverse.new_tensor(0.0))) / 2
    input_grad, weight_grad, encoder_grad = torch.autograd.grad(
        pair_loss, (inputs, graph.vgae.decoder[0].weight, graph.vgae.encoder.mu_proj.weight))
    segments = {"source_latent": (0, latent), "target_latent": (latent, 2*latent),
                "task_latent": (2*latent, 3*latent),
                "source_features": (3*latent, 3*latent+width),
                "target_features": (3*latent+width, 3*latent+2*width)}
    blocks = {name: {"input_gradient_l1": float(input_grad[..., start:end].abs().sum()),
                     "weight_gradient_l1": float(weight_grad[:, start:end].abs().sum())}
              for name, (start, end) in segments.items()}
    checks = {
        "pair_source_matches": torch.equal(pairwise[gi, gj, :width], features[gi]),
        "pair_target_matches": torch.equal(pairwise[gi, gj, width:], features[gj]),
        "reverse_swaps_features": torch.equal(pairwise[gj, gi], torch.cat([features[gj], features[gi]])),
        "decoder_source_target_swap": torch.equal(inputs[i, j, :latent], inputs[j, i, latent:2*latent]),
        "decoder_pair_matches": torch.equal(inputs[i, j, 3*latent:], pairwise[gi, gj]),
        "decoder_pair_reverse_matches": torch.equal(inputs[j, i, 3*latent:], pairwise[gj, gi]),
        "directed_inputs_differ": not torch.equal(inputs[i, j], inputs[j, i]),
        "all_gradients_finite": bool(torch.isfinite(input_grad).all() and torch.isfinite(weight_grad).all()
                                     and torch.isfinite(encoder_grad).all()),
    }
    report = {"checkpoint": str(args.checkpoint.resolve()), "question_id": args.question_id,
              "source": args.source_role, "target": args.target_role,
              "probability_forward": float(forward.detach()), "probability_reverse": float(reverse.detach()),
              "node_feature_difference_l2": float((features[gi]-features[gj]).norm()),
              "latent_difference_l2": float((inputs[i,j,:latent]-inputs[i,j,latent:2*latent]).detach().norm()),
              "pair_loss": float(pair_loss.detach()), "checks": checks, "gradient_blocks": blocks,
              "encoder_gradient_l1": float(encoder_grad.abs().sum()),
              "parameters_unchanged": all(torch.equal(value, checkpoint["vgae"][key])
                                          for key, value in graph.vgae.state_dict().items()),
              "note": "Diagnostic gradients use positive forward and negative reverse labels; no optimizer step."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
