"""A small ReLU MLP that exposes its hidden activations for probing and
supports per-unit reinitialisation (needed by every reset-based remedy).
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class ProbeMLP(nn.Module):
    """Feed-forward ReLU network with recorded hidden activations.

    After a forward pass, `self.activations` holds the post-ReLU output of
    each hidden layer (detached), for use by the plasticity metrics.
    """

    def __init__(self, in_dim: int, hidden: List[int], out_dim: int = 1):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_sizes = list(hidden)
        dims = [in_dim] + list(hidden)
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden))]
        )
        self.head = nn.Linear(dims[-1], out_dim)
        self.activations: List[torch.Tensor] = []
        self.reset_all()

    def reset_all(self) -> None:
        for lin in list(self.layers) + [self.head]:
            nn.init.kaiming_uniform_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.activations = []
        h = x
        for lin in self.layers:
            h = torch.relu(lin(h))
            self.activations.append(h.detach())
        return self.head(h)

    # --- per-unit surgery, shared by continual backprop and our controller ---

    @torch.no_grad()
    def reinit_units(self, layer_idx: int, unit_ids: torch.Tensor,
                     optimizer: torch.optim.Optimizer | None = None) -> int:
        """Reinitialise selected hidden units of `self.layers[layer_idx]`.

        Incoming weights/bias are re-sampled; the corresponding *outgoing*
        weights (in the next layer, or the head) are zeroed so the freshly
        initialised unit is introduced without shocking the function the
        network currently computes -- exactly the Mahmood/Dohare continual-
        backprop recipe. Optimiser moments for the touched rows/cols are
        cleared so stale Adam/momentum state does not immediately re-collapse
        the new unit.
        """
        if unit_ids.numel() == 0:
            return 0
        lin = self.layers[layer_idx]
        # fresh incoming weights for those units
        fresh = torch.empty_like(lin.weight)
        nn.init.kaiming_uniform_(fresh, nonlinearity="relu")
        lin.weight[unit_ids] = fresh[unit_ids]
        lin.bias[unit_ids] = 0.0
        # zero the outgoing weights that read from those units
        nxt = self.layers[layer_idx + 1] if layer_idx + 1 < len(self.layers) else self.head
        nxt.weight[:, unit_ids] = 0.0
        if optimizer is not None:
            self._clear_opt_state(optimizer, lin, rows=unit_ids)
            self._clear_opt_state(optimizer, nxt, cols=unit_ids)
        return int(unit_ids.numel())

    @staticmethod
    @torch.no_grad()
    def _clear_opt_state(optimizer, lin, rows=None, cols=None) -> None:
        state = optimizer.state
        for p in (lin.weight, lin.bias):
            st = state.get(p, None)
            if not st:
                continue
            for key, buf in st.items():
                if not torch.is_tensor(buf) or buf.shape != p.shape:
                    continue
                if rows is not None and p.ndim >= 1:
                    buf[rows] = 0.0
                if cols is not None and p.ndim == 2:
                    buf[:, cols] = 0.0

    @torch.no_grad()
    def outgoing_norm(self, layer_idx: int) -> torch.Tensor:
        """L2 norm of each hidden unit's outgoing weights, shape (n_units,)."""
        nxt = self.layers[layer_idx + 1] if layer_idx + 1 < len(self.layers) else self.head
        return nxt.weight.norm(dim=0)
