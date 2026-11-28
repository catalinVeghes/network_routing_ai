# Network Routing AI

A research project exploring AI-driven traffic routing and load balancing in computer networks using Graph Neural Networks (GNNs).

## Overview

The objective of this project is to investigate whether machine learning can provide fast, near-optimal traffic routing allocations as an alternative or fallback to traditional Linear Programming (LP) optimization.

Given a network topology, incoming traffic demands, alternative routing paths, middlebox capacities, and existing loads, the model predicts traffic allocation weights while attempting to minimize maximum middlebox utilization and preserve network feasibility.

## Model Architecture

The project implements an iterative, utilization-aware Graph Neural Network (`RoutingGNN`) using PyTorch.

The network is represented as a heterogeneous bipartite graph consisting of:

- **Path nodes:** Alternative routing paths associated with individual router-policy flows.
- **Middlebox nodes:** Network resources, including Firewalls (FW), Intrusion Detection Systems (IDS), Web Proxies (WP), and Traffic Measurement (TM).
- **Edges:** Connections between alternative paths and the middleboxes they traverse.

The model incorporates:

- Path-to-middlebox and middlebox-to-path message passing.
- Static and dynamic graph features.
- Demand-weighted message aggregation.
- Iterative middlebox utilization feedback.
- Residual refinement of routing logits.
- Per-flow softmax normalization.
- Support for variable network topologies and numbers of candidate paths.
- Aggregation of capacity-equivalent paths.

The current model uses 64 hidden dimensions and three iterative message-passing rounds.

## Setup

From the root directory containing `requirements.txt`, create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment.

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

Verify dependency compatibility:

```bash
python -m pip check
```

When finished, deactivate the environment:

```bash
deactivate
```

## Project Structure

```text
network_routing_ai/
├── notebooks/
├── simulations/
├── src/
│   ├── data.py
│   ├── evaluation.py
│   ├── model.py
│   ├── optimization.py
│   ├── train.py
│   └── poc_results/
│       └── model.pt
├── requirements.txt
└── README.md
```

- `simulations/` — Network simulation scenarios in JSONL format.
- `notebooks/` — Model inference, evaluation, visualization, and experimentation.
- `src/data.py` — Scenario loading, graph features, and path-weight expansion.
- `src/evaluation.py` - Validation, baseline comparisons, feasibility metrics, and plots.
- `src/model.py` — Iterative path-middlebox message-passing GNN (v2).
- `src/optimization.py` — Differentiable utilization, routing objective, and per-instance GD.
- `src/train.py` - Command-line training and experiment orchestration.
- `src/poc_results/` — Trained model checkpoint, experimental results, CSV files, and plots.

## Dataset

The current proof-of-concept experiment uses 5,000 network snapshots.

| Dataset | Scenarios | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Validation | 750 | 15% |
| Testing | 750 | 15% |
| Total | 5,000 | 100% |

Each JSONL file represents an entire network snapshot containing multiple edge routers, routing policies, alternative paths, and shared middleboxes.

The dataset is split at the network-snapshot level rather than the individual router or policy level to preserve dependencies between competing flows.

Each scenario includes reference allocations produced by:

- **LP:** Linear Programming optimization.
- **Random:** Uniform traffic distribution across original alternative paths.
- **Single:** Traffic allocation through a single selected path.

The experiment reported zero matching topology signatures between the training and test sets. Further verification using topology-only, node-label-independent signatures is needed to establish structural topology generalization conclusively.

## Optimization Objective

The primary objective is to minimize maximum middlebox utilization:

$$
\lambda = \max_{b \in B} u_b
$$

where the utilization of middlebox $b$ is:

$$
u_b =
\frac{
L_b^{initial} +
\sum_{p:b \in p} D_p w_p
}{
C_b
}
$$

Subject to per-flow traffic conservation:

$$
\sum_{p \in P_f} w_p = 1
$$

and nonnegative allocation weights:

$$
w_p \geq 0
$$

A routing allocation is considered capacity-feasible when:

$$
\lambda < 1
$$

The GNN enforces per-flow weight normalization through softmax. Middlebox capacity feasibility is evaluated independently after inference and is not guaranteed by the model architecture.

## Proof-of-Concept Results

Experimental artifacts are available in `src/poc_results/`.

### Training Performance

The model was trained for 10 epochs using 3,500 network snapshots.

| Epoch | Training Loss | Validation λ (Reported) | Validation Feasibility | Time (s) |
|---:|---:|---:|---:|---:|
| 1 | 1.0685 | 0.9682 | 90.0% | 51.7 |
| 2 | 1.0402 | 0.9638 | 93.6% | 55.8 |
| 3 | 1.0398 | 0.9626 | 93.7% | 60.6 |
| 4 | 1.0397 | 0.9626 | 94.8% | 66.5 |
| 5 | 1.0396 | 0.9615 | 93.6% | 55.0 |
| 6 | 1.0395 | 0.9618 | 94.8% | 43.9 |
| 7 | 1.0395 | 0.9625 | 95.3% | 41.7 |
| 8 | 1.0395 | 0.9609 | 94.4% | 41.7 |
| 9 | 1.0394 | 0.9609 | 95.1% | 44.3 |
| 10 | 1.0394 | 0.9607 | 95.6% | 47.6 |

The model demonstrates rapid initial convergence, with validation feasibility improving from 90.0% to 95.6%.

### Held-Out Test Performance

The model was evaluated on 750 LP-feasible network snapshots.

| Metric | Result |
|---|---:|
| Test scenarios | 750 |
| Mean λ gap vs. LP | +0.0064 |
| Median λ gap vs. LP | +0.0056 |
| Median relative λ (reported) | 0.959 |
| GNN feasibility preservation | 96.0% |
| Feasible GNN allocations | 720 / 750 |
| Infeasible GNN allocations | 30 / 750 |
| Mean GNN inference time | 3.6 ms |

The lambda gap is calculated as the difference between the GNN and LP maximum utilization values.

$$
\Delta\lambda = \lambda_{GNN} - \lambda_{LP}
$$

A smaller gap indicates a closer approximation to the LP reference solution.

### Baseline Comparison

| Routing Strategy | Feasibility | Feasible Scenarios | Mean Execution Time |
|---|---:|---:|---:|
| Linear Programming (LP) | 100.0% | 750 / 750 | Not measured |
| Gradient Descent (GD), 100 steps | 100.0% | 750 / 750 | 72.6 ms |
| Graph Neural Network (GNN) | 96.0% | 720 / 750 | 3.6 ms |
| Random Routing | 0.0% | 0 / 750 | Not measured |
| Single-Path Routing | 0.0% | 0 / 750 | Not measured |

The GNN achieves approximately:

- **20.2× faster inference** than the evaluated 100-step GD implementation.
- **95% lower execution time** compared with GD.
- **96% feasibility preservation** on LP-feasible test scenarios.
- A mean maximum utilization gap of **0.0064** relative to LP.

LP execution time is not currently available. Consequently, a direct execution-time comparison between LP and GNN has not yet been established.

## Model Inference

The pretrained model is available at:

```text
src/poc_results/model.pt
```

The model can be loaded without retraining and evaluated on individual JSONL network snapshots using the notebooks provided in `notebooks/`.

The inference workflow consists of:

1. Load the pretrained model checkpoint.
2. Load a network snapshot.
3. Construct the bipartite graph and node features.
4. Predict routing allocation weights.
5. Calculate middlebox loads and utilization.
6. Evaluate capacity feasibility.
7. Compare predicted allocations against the LP reference.

## Visualization and Evaluation

The evaluation notebooks support:

- LP vs. GNN path allocation weights.
- Network-wide middlebox loads.
- Middlebox capacity and utilization comparisons.
- Maximum lambda comparisons across routing strategies.
- Identification of infeasible GNN predictions.
- Analysis of overloaded middleboxes.
- Per-router and per-policy allocation analysis.

## Current Limitations

- The GNN does not mathematically guarantee capacity-feasible routing allocations.
- LP execution-time benchmarks are not yet available.
- Performance under actual LP timeouts or solver failures has not yet been established.
- Generalization to substantially larger networks and different topology families requires additional evaluation.
- Random and Single routing results reflect the current benchmark dataset and should not be generalized to all network conditions.
- The current results represent a proof-of-concept experiment rather than a production-ready routing system.

## Future Work

- Improve feasibility preservation and reduce the optimality gap relative to LP.
- Investigate hybrid GNN and Gradient Descent routing strategies.
- Use GNN predictions as warm-start solutions for conventional optimization.
- Develop adaptive correction mechanisms for infeasible predictions.
- Benchmark LP, GD, and GNN under identical execution-time constraints.
- Evaluate scalability across different network sizes and topology families.
- Conduct architecture and loss-function ablation studies.
- Evaluate robustness under changing traffic demands and middlebox failures.
- Investigate routing performance under LP timeouts and operational constraints.

## Project Status

**Active research — Proof of Concept**

The current results demonstrate the potential of iterative GNN-based routing to approximate LP solutions while significantly reducing computation time relative to the evaluated gradient-based optimization baseline. Further experiments are required to establish reliability, scalability, and practical suitability as a fallback routing mechanism.