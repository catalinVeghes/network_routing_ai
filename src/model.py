"""Iterative path–middlebox message-passing GNN (v2)."""
import torch
from torch import nn
from .data import PATH_DIM, BOX_DIM
from .optimization import utilization, flow_softmax, path_util_stats


class RoutingGNN(nn.Module):
    """Iterative path -> box -> path message passing with utilization feedback.

    The routing problem is coupled (every flow's best split depends on what the
    others do), so a single pass has to guess the equilibrium. Here each round
    recomputes the exact utilization implied by the current weights, feeds it
    back as dynamic features, and refines the logits residually.
    """

    def __init__(self, hidden=64, rounds=3):
        super().__init__()
        self.rounds = rounds
        self.path_net = nn.Sequential(nn.Linear(PATH_DIM + 3, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU())
        self.box_net = nn.Sequential(nn.Linear(BOX_DIM + 2 + hidden, hidden), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 1))

    def forward(self, s):
        ep, eb, flow = s["edge_path"], s["edge_box"], s["flow_idx"]
        n_paths, n_boxes = s["path_x"].shape[0], s["box_x"].shape[0]
        dem = s["demand_n"][ep, None]
        box_total = torch.zeros((n_boxes, 1)).index_add_(0, eb, dem).clamp_min(1e-6)
        path_len = torch.zeros((n_paths, 1)).index_add_(0, ep, torch.ones_like(dem)).clamp_min(1.)

        # Start from the dataset's random baseline and refine it.
        logits = torch.log(s["rand_share"].clamp_min(1e-8))
        w = flow_softmax(logits, flow, s["n_flows"])
        for _ in range(self.rounds):
            util = utilization(s, w)
            u_max, u_mean = path_util_stats(s, util)
            hp = self.path_net(torch.cat([s["path_x"], w[:, None],
                                          u_max[:, None], u_mean[:, None]], dim=1))

            # Boxes summarize the candidate paths competing for them.
            rel = util / util.max().clamp_min(1e-6)
            msg = torch.zeros((n_boxes, hp.shape[1])).index_add_(0, eb, hp[ep] * dem) / box_total
            hb = self.box_net(torch.cat([s["box_x"], util[:, None], rel[:, None], msg], dim=1))

            # Paths read their boxes and nudge their logits.
            ctx = torch.zeros_like(hp).index_add_(0, ep, hb[eb]) / path_len
            logits = logits + self.score(torch.cat([hp, ctx], dim=1)).squeeze(-1)
            w = flow_softmax(logits, flow, s["n_flows"])
        return w

