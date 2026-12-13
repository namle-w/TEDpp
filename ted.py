"""TED: Topological Evolution Dynamics for input-level backdoor detection.

Robust Backdoor Detection for Deep Learning via Topological Evolution Dynamics (IEEE S&P 2024).

Given a classifier and a small clean validation set with labels, TED follows an input through the
network. At every hooked layer it records how many validation samples are closer to the input than
the nearest validation sample of the input's predicted class (its *rank*). The ranks over all layers
form the input's trajectory. Clean inputs follow the trajectories of the validation set; poisoned
inputs leave them. A PCA fitted on the validation trajectories scores the deviation.

Python API::

    det = TED(model, device="cuda").fit(val_loader)     # val_loader yields (images, labels)
    scores = det.score(test_loader)                     # higher = more suspicious
    flags = det.predict(test_loader)                    # bool, scores > threshold

Command line (a torchvision ResNet18 classifier state dict; see ``--help``)::

    python ted.py --model resnet18.pth --num_classes 10 --cifar_stem \
        --val_dir data/val --clean_dir data/clean --poison_dir data/poisoned
"""
import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from pyod.models.pca import PCA
from sklearn import metrics
from torch.utils.data import DataLoader, Dataset


# --------------------------------------------------------------------------- #
# 1. Layer hooks
# --------------------------------------------------------------------------- #
def hooked_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Layers whose activations form the trajectory: Conv2d (not 1x1), ReLU and Linear."""
    out = []
    for i, m in enumerate(model.modules()):
        if isinstance(m, nn.Conv2d) and m.kernel_size != (1, 1):
            out.append((f"conv_{i}", m))
        elif isinstance(m, nn.ReLU):
            out.append((f"relu_{i}", m))
        elif isinstance(m, nn.Linear):
            out.append((f"linear_{i}", m))
    return out


class _Recorder:
    """Forward hooks that keep the flattened output of every hooked layer (last call wins)."""

    def __init__(self, model: nn.Module):
        self.acts: Dict[str, torch.Tensor] = {}
        self.handles = [m.register_forward_hook(self._hook(k)) for k, m in hooked_modules(model)]

    def _hook(self, key):
        def fn(_, __, out):
            self.acts[key] = out.detach().flatten(1).float().clone()
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


# --------------------------------------------------------------------------- #
# 2. Detector
# --------------------------------------------------------------------------- #
class TED:
    """Fit on a small labelled clean validation set; score arbitrary inputs.

    Args:
        model: classifier mapping images to logits.
        device: torch device.
        n_components: PCA rank of the trajectory model.
        contamination: tail fraction of the validation scores used as the detection threshold.
    """

    restrict_to_val_classes = False   # TED++ overrides: predictions only over classes seen in validation

    def __init__(self, model: nn.Module, device="cuda", n_components: int = 2,
                 contamination: float = 0.1):
        self.model = model.to(device).eval()
        self.device = device
        self.n_components = n_components
        self.contamination = contamination

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _cdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")

    def _predict(self, logits: torch.Tensor) -> torch.Tensor:
        if self.restrict_to_val_classes and getattr(self, "classes", None) is not None:
            cls = self.classes.to(logits.device)
            return cls[logits[:, cls].argmax(1)]
        return logits.argmax(1)

    def _layer_ref(self, key: str, d: torch.Tensor) -> None:
        """Hook for subclasses: called with the validation-validation distances of a layer."""

    def _rank(self, key: str, dist: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        """Rank of each input at one layer.

        ``dist``: (B, n_val) distances to the validation activations, ``pred``: (B,) predicted class.
        The rank is the number of validation samples that are closer than the nearest validation
        sample of class ``pred``. Infinite distances (a sample against itself) are ignored.
        """
        order = dist.argsort(dim=1)
        d_sorted = dist.gather(1, order)
        match = (self.ref_pred[order] == pred[:, None]) & torch.isfinite(d_sorted)
        found = match.any(1)
        pos = match.float().argmax(1)
        return torch.where(found, pos, torch.full_like(pos, self.worst))

    # -- fit --------------------------------------------------------------- #
    @torch.no_grad()
    def fit(self, val_loader: DataLoader) -> "TED":
        rec = _Recorder(self.model)
        logits, labels, chunks = [], [], {}
        for x, y in val_loader:
            logits.append(self.model(x.to(self.device)).cpu())
            labels.append(torch.as_tensor(y))
            for k, v in rec.acts.items():
                chunks.setdefault(k, []).append(v)
        rec.remove()
        logits, labels = torch.cat(logits), torch.cat(labels)
        self.layers = list(chunks)
        acts = {k: torch.cat(v) for k, v in chunks.items()}

        self.classes = torch.unique(labels)
        pred = self._predict(logits)
        keep = pred == labels                      # only correctly classified validation samples
        n_cls = len(self.classes)
        per_class = max(1, round(len(labels) / n_cls))
        self.val_per_class = per_class
        self.worst = n_cls * per_class - 1         # rank assigned to inputs far from their class
        self.ref_pred = pred[keep].to(self.device)
        self.ref_acts = {k: v[keep].to(self.device) for k, v in acts.items()}

        cols = []
        for k in self.layers:
            d = self._cdist(self.ref_acts[k], self.ref_acts[k])
            self._layer_ref(k, d)
            d.fill_diagonal_(float("inf"))         # a validation sample is not its own neighbour
            cols.append(self._rank(k, d, self.ref_pred))
        trajectories = torch.stack(cols, 1).cpu().numpy()
        if len(self.ref_pred) < 2 or trajectories.std(0).max() == 0:
            raise ValueError(
                f"{len(self.ref_pred)} of {len(labels)} validation samples are classified correctly and "
                "their rank trajectories are constant, so the PCA is undefined; "
                "use a trained classifier and more (or more varied) validation samples")
        self.pca = PCA(contamination=self.contamination,
                       n_components=min(self.n_components, trajectories.shape[1]))
        self.pca.fit(trajectories)
        return self

    # -- score ------------------------------------------------------------- #
    @torch.no_grad()
    def trajectories(self, loader: DataLoader) -> np.ndarray:
        """Rank trajectories of every input, shape (N, n_layers)."""
        rec = _Recorder(self.model)
        out = []
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            pred = self._predict(self.model(x.to(self.device)))
            cols = [self._rank(k, self._cdist(rec.acts[k], self.ref_acts[k]), pred) for k in self.layers]
            out.append(torch.stack(cols, 1).cpu())
        rec.remove()
        return torch.cat(out).numpy()

    def score(self, loader: DataLoader) -> np.ndarray:
        """PCA outlier score of each trajectory (higher = more suspicious)."""
        return self.pca.decision_function(self.trajectories(loader))

    @property
    def threshold(self) -> float:
        return float(self.pca.threshold_)

    def predict(self, loader: DataLoader) -> np.ndarray:
        return self.score(loader) > self.threshold


def evaluate(detector: TED, clean_loader: DataLoader, poison_loader: DataLoader) -> Dict[str, float]:
    """AUC / F1 / TPR / FPR on a mix of clean and triggered inputs."""
    s_clean, s_poison = detector.score(clean_loader), detector.score(poison_loader)
    y = np.r_[np.zeros(len(s_clean)), np.ones(len(s_poison))].astype(int)
    scores = np.r_[s_clean, s_poison]
    pred = (scores > detector.threshold).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"AUC": metrics.roc_auc_score(y, scores), "F1": metrics.f1_score(y, pred),
            "TPR": tp / max(tp + fn, 1), "FPR": fp / max(fp + tn, 1)}


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
class _ImageDir(Dataset):
    """All images below a directory (recursive), resized and normalised."""

    EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

    def __init__(self, root: str, size: int, mean, std):
        from torchvision import transforms
        self.files = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
                            if f.lower().endswith(self.EXT))
        if not self.files:
            raise FileNotFoundError(f"no images found under {root}")
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                      transforms.Normalize(mean, std)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(self.files[i]).convert("RGB")), 0


def _val_set(root: str, size: int, mean, std, per_class: Optional[int], seed: int):
    """Class-subfolder validation set; optionally ``per_class`` random samples of each class."""
    from torchvision import transforms
    from torchvision.datasets import ImageFolder
    ds = ImageFolder(root, transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                               transforms.Normalize(mean, std)]))
    if per_class is None:
        return ds
    rng = np.random.RandomState(seed)
    idx = []
    for c in range(len(ds.classes)):
        members = [i for i, (_, t) in enumerate(ds.samples) if t == c]
        idx += list(rng.choice(members, min(per_class, len(members)), replace=False))
    return torch.utils.data.Subset(ds, sorted(int(i) for i in idx))


def _load_resnet18(path: str, num_classes: int, cifar_stem: bool) -> nn.Module:
    from torchvision.models import resnet18
    net = resnet18(weights=None, num_classes=num_classes)
    if cifar_stem:  # 3x3 stride-1 stem without max-pool, as in CIFAR classifiers
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] missing={missing[:4]} unexpected={unexpected[:4]}")
    return net.eval()


def cli(detector_cls=TED, name: str = "TED"):
    p = argparse.ArgumentParser(description=f"{name} detection for a ResNet18 classifier.")
    p.add_argument("--model", required=True, help="state dict of a torchvision ResNet18 classifier")
    p.add_argument("--num_classes", type=int, required=True)
    p.add_argument("--cifar_stem", action="store_true", help="use the 3x3 CIFAR stem")
    p.add_argument("--val_dir", required=True,
                   help="clean validation images in one sub-folder per class (sorted folder name = class index)")
    p.add_argument("--val_per_class", type=int, default=None, help="random validation samples per class")
    p.add_argument("--clean_dir", required=True, help="clean test images")
    p.add_argument("--poison_dir", required=True, help="triggered test images")
    p.add_argument("--image_size", type=int, default=32)
    p.add_argument("--mean", type=float, nargs=3, default=(0.4914, 0.4822, 0.4465))
    p.add_argument("--std", type=float, nargs=3, default=(0.2023, 0.1994, 0.2010))
    p.add_argument("--components", type=int, default=2)
    p.add_argument("--contamination", type=float, default=0.1)
    if hasattr(detector_cls, "beta"):
        p.add_argument("--beta", type=float, default=detector_cls.beta, help="neighbour percentile factor")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = lambda d: DataLoader(_ImageDir(d, args.image_size, args.mean, args.std),
                                  batch_size=args.batch_size, shuffle=False)
    val = _val_set(args.val_dir, args.image_size, args.mean, args.std, args.val_per_class, args.seed)
    kw = {"beta": args.beta} if hasattr(args, "beta") else {}
    det = detector_cls(_load_resnet18(args.model, args.num_classes, args.cifar_stem), device,
                       args.components, args.contamination, **kw)
    det.fit(DataLoader(val, batch_size=args.batch_size, shuffle=False))
    print(f"{name}: {len(det.layers)} hooked layers, {len(det.ref_pred)} validation samples "
          f"({len(det.classes)} classes)")
    for k, v in evaluate(det, loader(args.clean_dir), loader(args.poison_dir)).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    cli()
