"""TED++: Submanifold-Aware Backdoor Detection via Layerwise Tubular-Neighbourhood Screening.

TED++ extends TED (``ted.py``) with two changes that make it work with very few clean samples:

  1. *Tubular neighbourhood*. Each validation sample gets a radius: the ``ceil(beta * m)``-th smallest
     distance to the other validation samples of its class (``m`` = validation samples per class).
     An input whose nearest same-class validation sample is farther than that radius lies off the class
     submanifold at this layer and receives the worst rank, instead of its raw rank.
  2. *Missing classes*. Predictions are restricted to the classes present in the validation set
     (nearest-neighbour label flipping), so classes without validation samples can be tolerated.

Python API::

    det = TEDpp(model, device="cuda").fit(val_loader)   # val_loader yields (images, labels)
    scores = det.score(test_loader)                     # higher = more suspicious
    flags = det.predict(test_loader)                    # bool, scores > threshold

Command line (a torchvision ResNet18 classifier state dict; see ``--help``)::

    python tedpp.py --model resnet18.pth --num_classes 10 --cifar_stem \
        --val_dir data/val --val_per_class 5 --clean_dir data/clean --poison_dir data/poisoned
"""
import math
from typing import Dict

import torch
import torch.nn as nn

from ted import TED, cli, evaluate  # noqa: F401  (evaluate is re-exported)


class TEDpp(TED):
    """TED with tubular-neighbourhood screening and missing-class tolerance.

    Args:
        beta: neighbour percentile factor; the tube radius of a validation sample is its
            ``ceil(beta * m)``-th nearest same-class validation distance.
        Other arguments as in :class:`ted.TED`.
    """

    beta = 0.5
    restrict_to_val_classes = True

    def __init__(self, model: nn.Module, device="cuda", n_components: int = 2,
                 contamination: float = 0.1, beta: float = 0.5):
        super().__init__(model, device, n_components, contamination)
        self.beta = beta
        self.radius: Dict[str, torch.Tensor] = {}

    def _layer_ref(self, key: str, d: torch.Tensor) -> None:
        """Tube radius of every validation sample at one layer (``d``: validation distances)."""
        same = self.ref_pred[:, None] == self.ref_pred[None, :]
        same.fill_diagonal_(False)
        dm = torch.where(same, d, torch.full_like(d, float("inf")))
        n_other = same.sum(1)
        k = max(1, math.ceil(self.beta * self.val_per_class))
        kk = torch.clamp(n_other, min=1, max=k)
        radius = dm.sort(1).values.gather(1, (kk - 1)[:, None]).squeeze(1)
        radius[n_other == 0] = float("inf")        # a class with one sample has no tube
        self.radius[key] = radius

    def _rank(self, key: str, dist: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        order = dist.argsort(dim=1)
        d_sorted = dist.gather(1, order)
        match = (self.ref_pred[order] == pred[:, None]) & torch.isfinite(d_sorted)
        found = match.any(1)
        pos = match.float().argmax(1)
        nearest = order.gather(1, pos[:, None]).squeeze(1)          # nearest same-class validation sample
        inside = d_sorted.gather(1, pos[:, None]).squeeze(1) <= self.radius[key][nearest]
        return torch.where(found & inside, pos, torch.full_like(pos, self.worst))


if __name__ == "__main__":
    cli(TEDpp, "TED++")
