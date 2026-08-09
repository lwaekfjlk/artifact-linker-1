#!/usr/bin/env python3
"""
Joint trainer for link prediction + attribute prediction.

Trains a shared GNN encoder with two decoder heads:
  - Link head: BCE loss on positive/negative edges
  - Attr head: MSE loss (logit space) on positive edges only

The link head's negative sampling teaches the encoder to distinguish
relevant from irrelevant pairs. This signal propagates through the
shared encoder to the attr head, enabling it to implicitly output
lower scores for unobserved pairs.

Best config (from ablation):
  - 1500 epochs with cosine LR schedule (lr=2e-3 → 1e-5)
  - attr_weight=5, neg_ratio=2, dropout=0.2
  - GATv2 backbone, hidden=128, 3 layers, 8 heads
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data

from ..models.gnn_joint_predictor import GNNJointPredictor
from ..utils.graph_utils import select_edge_metric_target


@dataclass
class JointTrainingConfig:
    epochs: int = 1500
    lr: float = 0.002
    weight_decay: float = 1e-5
    seed: int = 42
    neg_ratio: int = 2
    attr_weight: float = 5.0  # weight of attr loss relative to link loss
    use_cosine_lr: bool = True  # cosine annealing LR schedule
    use_ipw: bool = False  # inverse probability weighting for attr loss


@dataclass
class JointModelConfig:
    in_channels: int
    hidden_channels: int = 128
    num_layers: int = 3
    heads: int = 8
    dropout: float = 0.2
    backbone: str = "gatv2"
    model_type: str = "gatv2"  # "gatv2" | "gcn" | "ncn" | "ncnc" | "neognn" | "buddy"


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_base_link_model(config: JointModelConfig) -> nn.Module:
    """Build the base link prediction model for any architecture."""
    mt = config.model_type
    bb = mt if mt in ("gatv2", "gcn") else "gatv2"

    if mt in ("gatv2", "gcn"):
        from ..models.gnn_link_predictor import GNNLinkPredictor
        return GNNLinkPredictor(
            in_channels=config.in_channels, hidden_channels=config.hidden_channels,
            num_layers=config.num_layers, heads=config.heads, dropout=config.dropout,
            backbone=bb, decoder="bilinear",
        )
    elif mt in ("ncn", "ncnc"):
        from ..models.ncn_link_predictor import NCNLinkPredictor
        return NCNLinkPredictor(
            in_channels=config.in_channels, hidden_channels=config.hidden_channels,
            num_layers=config.num_layers, heads=config.heads, dropout=config.dropout,
            backbone=bb, use_completion=(mt == "ncnc"),
        )
    elif mt == "neognn":
        from ..models.neognn_link_predictor import NeoGNNLinkPredictor
        return NeoGNNLinkPredictor(
            in_channels=config.in_channels, hidden_channels=config.hidden_channels,
            num_layers=config.num_layers, heads=config.heads, dropout=config.dropout,
            backbone=bb,
        )
    elif mt == "buddy":
        from ..models.buddy_link_predictor import BUDDYLinkPredictor
        return BUDDYLinkPredictor(
            in_channels=config.in_channels, hidden_channels=config.hidden_channels,
            num_layers=config.num_layers, heads=config.heads, dropout=config.dropout,
            backbone=bb,
        )
    else:
        raise ValueError(f"Unknown model_type: {mt}")


def build_joint_model(config: JointModelConfig, device: torch.device, use_heckman: bool = False) -> GNNJointPredictor:
    """Build a joint model: wrap any GNN link predictor with an attr head."""
    base_model = _build_base_link_model(config)
    model = GNNJointPredictor(base_model, dropout=config.dropout, use_heckman=use_heckman)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    model.apply(init_weights)
    return model.to(device)


# Per-task checkpoint selection on val: metric key -> minimize?
# The joint model saves one checkpoint per task; each eval script loads its own.
TASK_METRICS = {
    "attr_pred": ("attr_mse", True),
    "attr_rank": ("attr_rho", False),
    "link_pred": ("link_ap", False),
    "link_rank": ("link_mrr", False),
}


class GNNJointTrainer:
    """Joint trainer for link + attribute prediction."""

    def __init__(self, model: GNNJointPredictor, device: torch.device, config: JointTrainingConfig):
        self.model = model
        self.device = device
        self.config = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = None
        if config.use_cosine_lr:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=config.epochs, eta_min=1e-5
            )
        self.best_metric: Optional[float] = None
        self.best_state: Optional[Dict] = None
        self._pos_set: Optional[set] = None
        self._model_ids: Optional[list] = None
        self._dataset_ids: Optional[list] = None

    def _init_neg_sampling(self, G: Data, attr_split: Data):
        if self._pos_set is not None:
            return
        self._pos_set = set()
        ei = G.edge_index.cpu().numpy()
        for u, v in zip(ei[0], ei[1]):
            self._pos_set.add((int(u), int(v)))
        si = attr_split.edge_label_index.cpu().numpy()
        for u, v in zip(si[0], si[1]):
            self._pos_set.add((int(u), int(v)))
        self._model_ids = sorted(set(int(x) for x in si[0]))
        self._dataset_ids = sorted(set(int(x) for x in si[1]))

    def _sample_negatives(self, num_neg: int) -> torch.Tensor:
        neg_edges = []
        attempts = 0
        max_attempts = num_neg * 10
        while len(neg_edges) < num_neg and attempts < max_attempts:
            m = self._model_ids[torch.randint(len(self._model_ids), (1,)).item()]
            d = self._dataset_ids[torch.randint(len(self._dataset_ids), (1,)).item()]
            if (m, d) not in self._pos_set:
                neg_edges.append([m, d])
            attempts += 1
        if not neg_edges:
            return torch.zeros(2, 0, dtype=torch.long)
        return torch.tensor(neg_edges, dtype=torch.long).t().contiguous()

    def train_epoch(self, G: Data, attr_split: Data) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        z = self.model.encode(G.x, G.edge_index)

        pos_edges = attr_split.edge_label_index
        num_pos = pos_edges.size(1)

        # --- Link loss: BCE on pos + neg ---
        self._init_neg_sampling(G, attr_split)
        num_neg = int(num_pos * self.config.neg_ratio)
        neg_edges = self._sample_negatives(num_neg).to(self.device)

        pos_link_logits = self.model.decode_link(z, pos_edges)
        link_loss = F.binary_cross_entropy_with_logits(
            pos_link_logits, torch.ones_like(pos_link_logits)
        )

        if neg_edges.size(1) > 0:
            neg_link_logits = self.model.decode_link(z, neg_edges)
            neg_link_loss = F.binary_cross_entropy_with_logits(
                neg_link_logits, torch.zeros_like(neg_link_logits)
            )
            link_loss = (link_loss + neg_link_loss) / 2

        # --- Attr loss: MSE in logit space (positive edges only) ---
        attr_logits = self.model.decode_attr(z, pos_edges, link_logits=pos_link_logits).squeeze(-1)
        y = attr_split.edge_label
        y_clipped = torch.clamp(y, min=1e-7, max=1 - 1e-7)
        y_logits = torch.log(y_clipped / (1 - y_clipped))
        if self.config.use_ipw:
            # IPW: up-weight "surprising" observations (low link probability)
            p = torch.sigmoid(pos_link_logits.detach())
            w = 1.0 / torch.clamp(p, min=0.1)  # clamp to avoid extreme weights
            w = w / w.mean()  # normalize so weights average to 1
            attr_loss = (w * (attr_logits - y_logits) ** 2).mean()
        else:
            attr_loss = F.mse_loss(attr_logits, y_logits)

        # --- Combined loss ---
        loss = link_loss + self.config.attr_weight * attr_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "loss": float(loss.detach().cpu()),
            "link_loss": float(link_loss.detach().cpu()),
            "attr_loss": float(attr_loss.detach().cpu()),
        }

    def _prepare_val(self, G: Data, val_split: Data):
        """Cache val structures + fixed negatives for the 4 selection metrics.

        Sampled once (seeded) so every epoch's val metric is comparable.
        """
        if getattr(self, "_val_ready", False):
            return
        self._init_neg_sampling(G, val_split)
        vi = val_split.edge_label_index.cpu().numpy()
        vy = val_split.edge_label.cpu().numpy()
        for u, v in zip(vi[0], vi[1]):
            self._pos_set.add((int(u), int(v)))  # never sample val edges as negatives

        # val positives grouped by dataset (for ranking metrics)
        self._val_by_ds: Dict[int, list] = {}
        for k in range(vi.shape[1]):
            self._val_by_ds.setdefault(int(vi[1, k]), []).append((int(vi[0, k]), float(vy[k])))

        g = torch.Generator().manual_seed(self.config.seed)
        val_ds = sorted(self._val_by_ds.keys())

        # fixed negative edges for link-pred AP (~5x positives)
        n_neg = min(vi.shape[1] * 5, 50000)
        negs, seen, att = [], set(), 0
        while len(negs) < n_neg and att < n_neg * 30:
            m = self._model_ids[torch.randint(len(self._model_ids), (1,), generator=g).item()]
            d = val_ds[torch.randint(len(val_ds), (1,), generator=g).item()]
            if (m, d) not in self._pos_set and (m, d) not in seen:
                seen.add((m, d)); negs.append([m, d])
            att += 1
        self._val_link_neg = (
            torch.tensor(negs, dtype=torch.long).t().contiguous().to(self.device)
            if negs else torch.zeros(2, 0, dtype=torch.long, device=self.device)
        )

        # per-dataset candidate lists for link-rank MRR (positives + up to 100 neg models)
        self._val_rank: Dict[int, Tuple[set, list]] = {}
        for d, mvs in self._val_by_ds.items():
            pos_models = [m for m, _ in mvs]
            negm, seen_m, a = [], set(pos_models), 0
            while len(negm) < 100 and a < 2000:
                m = self._model_ids[torch.randint(len(self._model_ids), (1,), generator=g).item()]
                if m not in seen_m and (m, d) not in self._pos_set:
                    seen_m.add(m); negm.append(m)
                a += 1
            self._val_rank[d] = (set(pos_models), pos_models + negm)
        self._val_ready = True

    @torch.no_grad()
    def evaluate(self, G: Data, val_split: Data) -> Dict[str, float]:
        """Per-task val metrics: attr-pred MSE, attr-rank rho, link-pred AP, link-rank MRR."""
        self.model.eval()
        self._prepare_val(G, val_split)
        z = self.model.encode(G.x, G.edge_index)

        # --- attribute: MSE (pred) + Spearman rho per-dataset (rank) ---
        attr_logits = self.model.decode_attr(z, val_split.edge_label_index).squeeze(-1)
        attr_preds = torch.sigmoid(torch.clamp(attr_logits, -10, 10)).cpu().numpy()
        y_true = val_split.edge_label.cpu().numpy()
        mse = float(np.mean((attr_preds - y_true) ** 2))
        vi = val_split.edge_label_index.cpu().numpy()
        gp: Dict[int, list] = {}; gt: Dict[int, list] = {}
        for k in range(vi.shape[1]):
            d = int(vi[1, k]); gp.setdefault(d, []).append(attr_preds[k]); gt.setdefault(d, []).append(y_true[k])
        rhos = []
        for d in gp:
            if len(gp[d]) >= 2 and len(set(gt[d])) > 1:
                r, _ = spearmanr(gp[d], gt[d])
                if not np.isnan(r):
                    rhos.append(r)
        attr_rho = float(np.mean(rhos)) if rhos else 0.0

        # --- link: AP (pred) + MRR per-dataset (rank) ---
        pos_scores = torch.sigmoid(self.model.decode_link(z, val_split.edge_label_index)).cpu().numpy()
        if self._val_link_neg.size(1) > 0:
            neg_scores = torch.sigmoid(self.model.decode_link(z, self._val_link_neg)).cpu().numpy()
        else:
            neg_scores = np.array([])
        labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
        scores = np.concatenate([pos_scores, neg_scores])
        link_ap = float(average_precision_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.0

        mrrs = []
        for d, (posset, cand) in self._val_rank.items():
            edges = torch.tensor([[m, d] for m in cand], dtype=torch.long, device=self.device).t()
            sc = torch.sigmoid(self.model.decode_link(z, edges)).cpu().numpy()
            for rank, idx in enumerate(np.argsort(-sc), start=1):
                if cand[idx] in posset:
                    mrrs.append(1.0 / rank); break
        link_mrr = float(np.mean(mrrs)) if mrrs else 0.0

        return {"attr_mse": mse, "attr_rho": attr_rho, "link_ap": link_ap, "link_mrr": link_mrr}

    def train(self, G_train: Data, split_train: Data, G_val: Data, split_val: Data, verbose: bool = True):
        # Track a separate best checkpoint per task, each selected on its own val metric.
        self.best_states: Dict[str, Optional[Dict]] = {t: None for t in TASK_METRICS}
        self._best_vals: Dict[str, Optional[float]] = {t: None for t in TASK_METRICS}
        for epoch in range(1, self.config.epochs + 1):
            losses = self.train_epoch(G_train, split_train)

            eval_freq = 10 if epoch <= 50 else 25
            if epoch % eval_freq == 0 or epoch == self.config.epochs:
                self.model.eval()
                m = self.evaluate(G_train, split_val)
                improved = []
                for task, (key, minimize) in TASK_METRICS.items():
                    val = m[key]
                    cur = self._best_vals[task]
                    if cur is None or (val < cur if minimize else val > cur):
                        self._best_vals[task] = val
                        self.best_states[task] = {k: v.cpu() for k, v in self.model.state_dict().items()}
                        improved.append(task)
                if verbose:
                    print(
                        f"epoch {epoch:04d} | loss {losses['loss']:.4f} | "
                        f"val attr_mse {m['attr_mse']:.4f} rho {m['attr_rho']:.4f} "
                        f"link_ap {m['link_ap']:.4f} mrr {m['link_mrr']:.4f} | "
                        f"best@ {'+'.join(improved) if improved else '-'}"
                    )
                self.model.train()

        # final-epoch weights (no-selection baseline; cosine LR has annealed to ~1e-5)
        self.best_states["last"] = {k: v.cpu() for k, v in self.model.state_dict().items()}

        if verbose:
            summary = ", ".join(
                f"{t}={self._best_vals[t]:.4f}" for t in TASK_METRICS if self._best_vals[t] is not None
            )
            print(f"Best val per task: {summary}")

    def save_model(self, path: str | Path, config: JointModelConfig):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        states = getattr(self, "best_states", None) or {}
        fallback = {k: v.cpu() for k, v in self.model.state_dict().items()}
        per_task = {t: (states.get(t) or fallback) for t in (list(TASK_METRICS) + ["last"])}
        torch.save({
            "model_type": "joint",
            "model_config": {
                "in_channels": config.in_channels,
                "hidden_channels": config.hidden_channels,
                "num_layers": config.num_layers,
                "heads": config.heads,
                "dropout": config.dropout,
                "backbone": config.backbone,
                "gnn_model_type": config.model_type,
            },
            "use_heckman": getattr(self.model, "use_heckman", False),
            "per_task_state_dict": per_task,
            "best_val": getattr(self, "_best_vals", {}),
            "model_state_dict": per_task["attr_pred"],  # backward-compat default
        }, path)
