"""Scenario loading, graph features, and path-weight expansion."""
import json
from pathlib import Path
import numpy as np
import torch
from .optimization import utilization

TYPES = ("FW", "IDS", "WP", "TM")
PATH_DIM = 9
BOX_DIM = 8


def to_tensor(x, dtype=torch.float32):
    # Some PyTorch/NumPy combinations cannot infer the dtype of NumPy scalars.
    # Going through built-in Python lists with an explicit dtype is portable.
    return torch.tensor(np.asarray(x).tolist(), dtype=dtype)



def load_scenario(filename):
    """Read a whole JSONL file and create one small bipartite graph."""
    routers = {}
    with open(filename, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                for router, methods in item.items():
                    if router in routers:
                        raise ValueError(f"Duplicate router {router} in {filename}")
                    routers[router] = methods
    if not routers:
        raise ValueError(f"Empty scenario: {filename}")

    capacity, initial = {}, {}
    flows = []
    reported = {}  # method -> globally reported lambda

    for router, methods in sorted(routers.items()):
        for method in ("LP", "rand", "single"):
            if method not in methods:
                raise ValueError(f"Missing {method} in {filename}")
            for policy in methods[method].values():
                lam = float(policy["output"]["lambda"])
                if method in reported and abs(reported[method] - lam) > 1e-5:
                    raise ValueError(f"{method} lambda differs across routers")
                reported.setdefault(method, lam)

        for policy_id, rec in methods["LP"].items():
            for b, c in rec["middlebox_capacity"].items():
                if b in capacity and capacity[b] != float(c):
                    raise ValueError(f"Inconsistent capacity for {b}")
                capacity[b] = float(c)
            for b, load in rec["current_load"].items():
                if b in initial and initial[b] != float(load):
                    raise ValueError(f"Inconsistent initial load for {b}")
                initial[b] = float(load)
            paths = rec["alternative_paths"]
            if not paths:
                raise ValueError(f"No paths for {router}:{policy_id}")
            if abs(sum(float(x) for x in rec["weights"].values()) - 1) > 1e-5:
                raise ValueError(f"LP weights are not normalized: {router}:{policy_id}")

            # Aggregate identical middlebox sequences within a flow: they have
            # the same resource effect but LP may choose arbitrary duplicates.
            groups = {}
            for path in paths:
                chain = tuple(path["middleboxes"])
                if not chain:
                    raise ValueError(f"Path with no middleboxes in {router}:{policy_id}")
                groups.setdefault(chain, {"weight": 0.0, "ids": []})
                groups[chain]["weight"] += float(rec["weights"][path["id"]])
                groups[chain]["ids"].append(path["id"])
            flows.append((f"{router}:{policy_id}", float(rec["traffic_volume"]),
                          len(paths), groups))

    box_names = sorted(capacity)
    box_id = {name: i for i, name in enumerate(box_names)}
    cap = np.array([capacity[b] for b in box_names], dtype=np.float32)
    load0 = np.array([initial.get(b, 0.0) for b in box_names], dtype=np.float32)
    if np.any(cap <= 0):
        raise ValueError(f"Nonpositive capacity in {filename}")
    # Per-scenario scale replaces the hard-coded 100_000 constants, so the model
    # does not depend on the units of capacity and traffic.
    scale = float(np.median(cap))

    flow_ids, flow_names = [], []
    path_chains, path_demands, teacher = [], [], []
    path_groups, num_candidates, rand_share = [], [], []
    for fi, (name, demand, n_orig, groups) in enumerate(flows):
        flow_names.append(name)
        for chain, entry in groups.items():
            flow_ids.append(fi)
            path_chains.append(chain)
            path_demands.append(demand)
            teacher.append(entry["weight"])
            path_groups.append(entry["ids"])
            num_candidates.append(len(groups))
            # Share of the "rand" baseline that lands on this chain: it splits
            # uniformly over ORIGINAL paths, so duplicates count several times.
            rand_share.append(len(entry["ids"]) / n_orig)

    n_boxes = len(box_names)
    path_demands = np.asarray(path_demands, dtype=np.float32)
    flow_ids = np.asarray(flow_ids, dtype=np.int64)
    teacher = np.asarray(teacher, dtype=np.float32)
    rand_share = np.asarray(rand_share, dtype=np.float32)
    num_candidates = np.asarray(num_candidates, dtype=np.float32)
    edge_path, edge_box = [], []
    for i, chain in enumerate(path_chains):
        for b in chain:
            if b not in box_id:
                raise ValueError(f"Path refers to unknown box {b}")
            edge_path.append(i)
            edge_box.append(box_id[b])
    edge_path = np.asarray(edge_path, dtype=np.int64)
    edge_box = np.asarray(edge_box, dtype=np.int64)

    # Utilization under the dataset's random baseline (uniform over original paths).
    pressure = np.zeros(n_boxes, dtype=np.float32)
    np.add.at(pressure, edge_box, (path_demands * rand_share)[edge_path])
    random_util = (load0 + pressure) / cap
    box_degree = np.bincount(edge_box, minlength=n_boxes).astype(np.float32)
    box_feat = []
    for i, b in enumerate(box_names):
        onehot = [float(b.startswith(kind)) for kind in TYPES]
        box_feat.append([cap[i] / scale, load0[i] / cap[i], random_util[i],
                         np.log1p(box_degree[i]) / 6., *onehot])

    path_feat = []
    for i, chain in enumerate(path_chains):
        ids = [box_id[b] for b in chain]
        u = random_util[ids]
        c = cap[ids]
        d = path_demands[i]
        path_feat.append([d / scale, np.log1p(d / c.min()), len(ids) / 4.,
                          np.log1p(num_candidates[i]) / 4., c.min() / scale,
                          float(u.mean()), float(u.max()), float(random_util.max()),
                          float(rand_share[i])])

    signature = hash((tuple(box_names), tuple(cap.tolist()), tuple(sorted(path_chains))))
    sample = {
        "path_x": to_tensor(path_feat),
        "box_x": to_tensor(box_feat),
        "edge_path": to_tensor(edge_path, torch.long),
        "edge_box": to_tensor(edge_box, torch.long),
        "flow_idx": to_tensor(flow_ids, torch.long),
        "demand": to_tensor(path_demands),
        "demand_n": to_tensor(path_demands / scale),
        "cap": to_tensor(cap),
        "initial_load": to_tensor(load0),
        "target": to_tensor(teacher),
        "rand_share": to_tensor(rand_share),
        "lp_lambda": float(reported["LP"]),
        "rand_lambda": float(reported["rand"]),
        "single_lambda": float(reported["single"]),
        "n_flows": len(flows),
        "flow_names": flow_names,
        "path_groups": path_groups,
        "box_names": box_names,
        "path_chains": path_chains,
        "file": Path(filename).name,
        "signature": signature,  # topology only: ignores traffic volumes and loads
    }
    # Sanity check: the LP weights should reproduce the reported global lambda.
    lp_util = utilization(sample, sample["target"])
    reconstructed = lp_util.max().item()
    if abs(reconstructed - sample["lp_lambda"]) > 5e-5:
        raise ValueError(f"LP lambda mismatch in {filename}: {reconstructed} vs {sample['lp_lambda']}")
    sample["lp_util"] = lp_util
    return sample



def expand_path_weights(s, grouped_weights):
    """Map unique-chain predictions back to the original h1, h2, ... IDs.

    Identical chains are capacity-equivalent with this data representation, so
    their group weight is divided equally across their original path IDs.
    """
    answer = {}
    for i, path_ids in enumerate(s["path_groups"]):
        flow = s["flow_names"][int(s["flow_idx"][i])]
        answer.setdefault(flow, {})
        for path_id in path_ids:
            answer[flow][path_id] = float(grouped_weights[i]) / len(path_ids)
    return answer

