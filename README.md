# Network ROUTING AI

A research project for AI-driven routing and load balancing in computer networks.

## Setup

From the directory containing `requirements.txt`, create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

When finished, deactivate the environment:

```bash
deactivate
```

## `src/poc_results`:
Loading 5000 scenarios (cached in memory) ...
  parsed 500/5000
  parsed 1000/5000
  parsed 1500/5000
  parsed 2000/5000
  parsed 2500/5000
  parsed 3000/5000
  parsed 3500/5000
  parsed 4000/5000
  parsed 4500/5000
  parsed 5000/5000
Network snapshots: train=3500, val=750, test=750
Each JSONL file = one snapshot; do not split by router or policy.
Topology overlap: 0/750 test scenarios have the same topology as a training scenario (traffic/load may differ).
Epoch 01: train loss=1.0685  val lambda(rel)=0.9682  val feasible=90.0%  elapsed=51.7s
Epoch 02: train loss=1.0402  val lambda(rel)=0.9638  val feasible=93.6%  elapsed=55.8s
Epoch 03: train loss=1.0398  val lambda(rel)=0.9626  val feasible=93.7%  elapsed=60.6s
Epoch 04: train loss=1.0397  val lambda(rel)=0.9626  val feasible=94.8%  elapsed=66.5s
Epoch 05: train loss=1.0396  val lambda(rel)=0.9615  val feasible=93.6%  elapsed=55.0s
Epoch 06: train loss=1.0395  val lambda(rel)=0.9618  val feasible=94.8%  elapsed=43.9s
Epoch 07: train loss=1.0395  val lambda(rel)=0.9625  val feasible=95.3%  elapsed=41.7s
Epoch 08: train loss=1.0395  val lambda(rel)=0.9609  val feasible=94.4%  elapsed=41.7s
Epoch 09: train loss=1.0394  val lambda(rel)=0.9609  val feasible=95.1%  elapsed=44.3s
Epoch 10: train loss=1.0394  val lambda(rel)=0.9607  val feasible=95.6%  elapsed=47.6s

TEST: lambda gap vs LP: mean=+0.0064  median=+0.0056  (relative lambda: median=0.959)
LP-feasible scenarios kept feasible by GNN    = 96.0% (750 cases)
LP-feasible scenarios kept feasible by GD     = 100.0% (750 cases)
LP-feasible scenarios kept feasible by Random = 0.0% (750 cases)
LP-feasible scenarios kept feasible by Single = 0.0% (750 cases)
Mean inference time: GNN 3.6 ms, per-instance GD (100 steps) 72.6 ms
(LP solve time is not in the dataset: time your solver separately for a speed comparison.)
Plots + CSV + model: /Users/CVeghes/Desktop/network_routing_ai/src/poc_results
