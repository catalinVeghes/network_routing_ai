"""Command-line training and experiment orchestration."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from .data import load_scenario, expand_path_weights
from .model import RoutingGNN
from .optimization import utilization, compute_loss
from .evaluation import quick_eval, evaluate, plots, feasibility


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Folder containing 1 JSONL per simulation")
    parser.add_argument("--out", type=Path, default=Path("poc_results"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-files", type=int, default=0, help="0=use every file")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8, help="scenarios per gradient step")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3, help="message-passing rounds")
    parser.add_argument("--imitation-weight", type=float, default=0.0,
                        help="weight of the optional LP utilization-profile term (0=off)")
    parser.add_argument("--gd-steps", type=int, default=100,
                        help="steps of the per-instance gradient-descent baseline (0=skip)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    files = sorted(args.data.rglob("*.jsonl"))
    if args.max_files:
        random.shuffle(files)
        files = files[:args.max_files]
    if len(files) < 2:
        raise ValueError("Need at least 2 simulation files (ideally hundreds or thousands)")
    random.shuffle(files)

    print(f"Loading {len(files)} scenarios (cached in memory) ...", flush=True)
    scenarios = []
    for i, file in enumerate(files, 1):
        scenarios.append(load_scenario(file))
        if i % 500 == 0:
            print(f"  parsed {i}/{len(files)}", flush=True)

    n_test = max(1, round(len(scenarios) * .15))
    n_val = max(1, round(len(scenarios) * .15)) if len(scenarios) >= 4 else 0
    test = scenarios[:n_test]
    val = scenarios[n_test:n_test + n_val]
    train = scenarios[n_test + n_val:]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Network snapshots: train={len(train)}, val={len(val)}, test={len(test)}")
    print("Each JSONL file = one snapshot; do not split by router or policy.")
    train_sigs = {s["signature"] for s in train}
    shared = sum(s["signature"] in train_sigs for s in test)
    print(f"Topology overlap: {shared}/{len(test)} test scenarios have the same topology "
          f"as a training scenario (traffic/load may differ).")

    model = RoutingGNN(hidden=args.hidden, rounds=args.rounds)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history, val_history = [], []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        model.train()
        total = 0.
        started = time.perf_counter()
        for start in range(0, len(train), args.batch_size):
            batch = train[start:start + args.batch_size]
            optimizer.zero_grad()
            for sample in batch:
                loss, _ = compute_loss(model, sample, args.imitation_weight)
                (loss / len(batch)).backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        train_loss = total / len(train)
        history.append(train_loss)
        msg = f"Epoch {epoch:02d}: train loss={train_loss:.4f}"
        if val:
            val_score, val_rate = quick_eval(model, val)
            val_history.append(val_score)
            msg += f"  val lambda(rel)={val_score:.4f}  val feasible={val_rate:.1%}"
            # Select checkpoints by the metric we care about, not the training loss.
            if val_score < best_val:
                best_val = val_score
                torch.save(model.state_dict(), args.out / "model.pt")
        else:
            torch.save(model.state_dict(), args.out / "model.pt")
        print(msg + f"  elapsed={time.perf_counter()-started:.1f}s", flush=True)

    model.load_state_dict(torch.load(args.out / "model.pt", map_location="cpu", weights_only=True))
    records = evaluate(model, test, args.gd_steps)
    with open(args.out / "test_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "lp", "gnn", "gd", "random", "single",
                                               "gnn_ms", "gd_ms"])
        writer.writeheader()
        writer.writerows(records)
    plots(history, val_history, records, args.out)

    # Example actual per-path routing weights for the first held-out scenario.
    with torch.no_grad():
        example = test[0]
        weights = model(example)
        prediction = {
            "scenario_file": example["file"],
            "predicted_lambda": float(utilization(example, weights).max()),
            "lp_lambda": example["lp_lambda"],
            "weights_by_flow": expand_path_weights(example, weights),
        }
    (args.out / "example_weights.json").write_text(
        json.dumps(prediction, indent=2) + "\n", encoding="utf-8"
    )

    gaps = np.array([r["gnn"] - r["lp"] for r in records])
    ratios = np.array([r["gnn"] / max(r["lp"], 1.0) for r in records])
    print(f"\nTEST: lambda gap vs LP: mean={gaps.mean():+.4f}  median={np.median(gaps):+.4f}  "
          f"(relative lambda: median={np.median(ratios):.3f})")
    for label, key in (("GNN", "gnn"), ("GD", "gd"), ("Random", "random"), ("Single", "single")):
        rate, n_valid = feasibility(records, key)
        if not np.isnan(rate):
            print(f"LP-feasible scenarios kept feasible by {label:<6} = {rate:.1%} ({n_valid} cases)")
    print(f"Mean inference time: GNN {np.mean([r['gnn_ms'] for r in records]):.1f} ms"
          + (f", per-instance GD ({args.gd_steps} steps) "
             f"{np.nanmean([r['gd_ms'] for r in records]):.1f} ms" if args.gd_steps else ""))
    print("(LP solve time is not in the dataset: time your solver separately for a speed comparison.)")
    below = [r["file"] for r in records
             for key in ("gnn", "gd") if r[key] < r["lp"] - 1e-4]
    if below:
        print(f"WARNING: {len(below)} result(s) beat the LP optimum by >1e-4 "
              f"(LP not optimal, or a bug): {sorted(set(below))[:5]}")
    print(f"Plots + CSV + model: {args.out.resolve()}")



if __name__ == "__main__":
    main()
