"""Validation, baseline comparisons, feasibility metrics, and plots."""
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from .optimization import utilization, optimize_instance


def quick_eval(model, scenarios):
    """Validation metrics: mean lambda/max(LP lambda, 1) and feasibility rate."""
    model.eval()
    scores, kept, feasible_cases = [], 0, 0
    with torch.no_grad():
        for s in scenarios:
            lam = float(utilization(s, model(s)).max())
            scores.append(lam / max(s["lp_lambda"], 1.0))
            if s["lp_lambda"] < 1:
                feasible_cases += 1
                kept += lam < 1
    rate = kept / feasible_cases if feasible_cases else float("nan")
    return float(np.mean(scores)), rate



def evaluate(model, scenarios, gd_steps):
    model.eval()
    records = []
    for s in scenarios:
        started = time.perf_counter()
        with torch.no_grad():
            w = model(s)
        gnn_ms = (time.perf_counter() - started) * 1000.
        rec = {"file": s["file"], "lp": s["lp_lambda"],
               "gnn": float(utilization(s, w).max()),
               "gd": float("nan"), "random": s["rand_lambda"],
               "single": s["single_lambda"], "gnn_ms": gnn_ms, "gd_ms": float("nan")}
        if gd_steps > 0:
            rec["gd"], rec["gd_ms"] = optimize_instance(s, gd_steps)
        records.append(rec)
    return records



def plots(history, val_history, records, out):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o", label="Train loss")
    ax.set(xlabel="Epoch", ylabel="Mean training loss", title="Training history")
    ax.grid(alpha=.25)
    if val_history:
        ax2 = ax.twinx()
        ax2.plot(range(1, len(val_history) + 1), val_history, marker="s",
                 color="tab:orange", label="Val lambda / max(LP, 1)")
        ax2.set_ylabel("Validation lambda (relative)")
        lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
        ax.legend(lines, [h.get_label() for h in lines])
    else:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "training_loss.png", dpi=150)
    plt.close(fig)

    lp = np.array([x["lp"] for x in records])
    gnn = np.array([x["gnn"] for x in records])
    gd = np.array([x["gd"] for x in records])
    has_gd = not np.all(np.isnan(gd))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(lp, gnn, alpha=.7, label="GNN")
    if has_gd:
        ax.scatter(lp, gd, alpha=.5, marker="x", label="Per-instance GD")
    lim = max(1.05, lp.max(), gnn.max(), np.nanmax(gd) if has_gd else 0) * 1.05
    ax.plot([0, lim], [0, lim], "--", alpha=.7, label="Matches LP")
    ax.axhline(1, ls=":", color="black", label="Capacity threshold")
    ax.set(xlabel="LP lambda", ylabel="Method lambda", title="Held-out test scenarios",
           xlim=(0, lim), ylim=(0, lim))
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "lp_vs_gnn.png", dpi=150)
    plt.close(fig)

    methods = [("LP", "lp"), ("GNN", "gnn"), ("GD", "gd"), ("Random", "random"), ("Single", "single")]
    labels, medians = [], []
    for label, key in methods:
        values = np.array([r[key] for r in records], dtype=float)
        if not np.all(np.isnan(values)):
            labels.append(label)
            medians.append(float(np.nanmedian(values)))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, medians)
    ax.axhline(1, ls="--", color="black", alpha=.65, label="Capacity threshold")
    ax.set(ylabel="Median lambda (lower is better)", title="Held-out comparison (median)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "median_lambda.png", dpi=150)
    plt.close(fig)



def feasibility(records, key):
    valid = [r for r in records if r["lp"] < 1 and not np.isnan(r[key])]
    rate = (sum(r[key] < 1 for r in valid) / len(valid)) if valid else float("nan")
    return rate, len(valid)

