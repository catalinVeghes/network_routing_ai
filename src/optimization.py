"""Differentiable utilization, routing objective, and per-instance GD."""
import time
import torch
import torch.nn.functional as F

OVERLOAD_WEIGHT = 1.0
SMOOTH_TEMP = 30.0


def utilization(s, weights):
    """Exact differentiable middlebox utilization induced by route weights."""
    extra = torch.zeros_like(s["cap"])
    extra.index_add_(0, s["edge_box"],
                     s["demand"][s["edge_path"]] * weights[s["edge_path"]])
    return (s["initial_load"] + extra) / s["cap"]



def flow_softmax(logits, flow, n_flows):
    """Vectorized per-flow softmax: every router-policy's weights sum to 1."""
    maxes = torch.full((n_flows,), -1e9, dtype=logits.dtype)
    maxes = maxes.scatter_reduce(0, flow, logits, reduce="amax", include_self=True)
    exp = torch.exp(logits - maxes[flow])
    den = torch.zeros((n_flows,), dtype=exp.dtype)
    den.index_add_(0, flow, exp)
    return exp / den[flow]



def path_util_stats(s, util):
    """Max and mean utilization over the middleboxes of each path."""
    ep, eb = s["edge_path"], s["edge_box"]
    n_paths = s["path_x"].shape[0]
    gathered = util[eb]
    umax = torch.full((n_paths,), -1e9, dtype=util.dtype)
    umax = umax.scatter_reduce(0, ep, gathered, reduce="amax", include_self=True)
    usum = torch.zeros(n_paths, dtype=util.dtype).index_add_(0, ep, gathered)
    count = torch.zeros(n_paths, dtype=util.dtype).index_add_(0, ep, torch.ones_like(gathered))
    return umax, usum / count.clamp_min(1.)



def loss_from_weights(s, w, ref, imitation_weight=0.0):
    """Scale-aware objective shared by the GNN and the per-instance baseline.

    util is divided by `ref` so scenarios of different difficulty contribute
    comparable gradients. The overload penalty is a sum (not a mean) so its
    strength does not shrink as the network grows.
    """
    util = utilization(s, w)
    rel = util / ref
    # Smooth max gives a gradient to every heavily used box.
    smooth_lambda = torch.logsumexp(SMOOTH_TEMP * rel, dim=0) / SMOOTH_TEMP
    overload = F.relu(rel - 1.).square().sum()
    loss = smooth_lambda + OVERLOAD_WEIGHT * overload
    if imitation_weight > 0:
        # Match the LP's achieved utilization profile, not its non-unique weights.
        loss = loss + imitation_weight * (util - s["lp_util"]).abs().mean()
    return loss, util



def compute_loss(model, s, imitation_weight=0.0):
    w = model(s)
    # Floored at 1: feasible scenarios use raw lambda, infeasible ones are relative to LP.
    ref = max(s["lp_lambda"], 1.0)
    loss, util = loss_from_weights(s, w, ref, imitation_weight)
    return loss, float(util.max().detach())



def optimize_instance(s, steps, lr=0.1):
    """No-learning baseline: gradient descent on this scenario's own weights."""
    started = time.perf_counter()
    with torch.enable_grad():
        logits = torch.log(s["rand_share"].clamp_min(1e-8)).clone().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        best = float("inf")
        for _ in range(steps):
            opt.zero_grad()
            w = flow_softmax(logits, s["flow_idx"], s["n_flows"])
            loss, util = loss_from_weights(s, w, ref=1.0)
            best = min(best, float(util.max().detach()))
            loss.backward()
            opt.step()
    with torch.no_grad():
        w = flow_softmax(logits, s["flow_idx"], s["n_flows"])
        best = min(best, float(utilization(s, w).max()))
    return best, (time.perf_counter() - started) * 1000.

