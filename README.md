# TED++: Submanifold-Aware Backdoor Detection via Layerwise Tubular-Neighbourhood Screening

<p align="center">
  <a href="https://arxiv.org/abs/2510.14299"><img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-red?style=for-the-badge"></a>
  <a href="https://ieeexplore.ieee.org/document/11391882/"><img alt="IEEE" src="https://img.shields.io/badge/Paper-IEEE-00629B?style=for-the-badge"></a>
  <a href="assets/tedpp_poster.pdf"><img alt="Poster" src="https://img.shields.io/badge/Poster-PDF-blue?style=for-the-badge"></a>
  <a href="assets/tedpp_slides.pdf"><img alt="Slides" src="https://img.shields.io/badge/Slides-PDF-green?style=for-the-badge"></a>
</p>

TED++ screens the inputs of a deployed image classifier for backdoor triggers. It needs only the classifier and a
handful of clean, labelled validation images (**5 per class** in the paper): no training data, no knowledge of the
attack, no access to the poisoned training set.

Instead of judging an input at a single layer, TED++ follows it through the network and checks, layer by layer,
whether it stays inside the thin tube that the clean samples of its predicted class occupy. Clean inputs stay in the
tube along the whole trajectory; triggered inputs drift out of it.

This repository contains TED (Mo et al., IEEE S&P 2024) and TED++ as two small, self-contained files.

## Method

<p align="center">
  <img src="assets/diagram.png" alt="Overview of TED++" width="100%">
</p>

*Overview of TED++.* The clean validation samples define, at every hooked layer, a tubular neighbourhood around each
class. An input is ranked against the validation samples at each layer, the ranks across layers form its trajectory,
and a PCA fitted on the validation trajectories scores how far the trajectory deviates.

| Step | What happens | Code |
|---|---|---|
| Hook | Record the outputs of every Conv2d (not 1x1), ReLU and Linear layer. | `hooked_modules` |
| Rank | At each layer, the rank of an input is the number of validation samples that are closer to it than the nearest validation sample of its predicted class. | `TED._rank` |
| Tube (TED++) | Each validation sample gets a radius, its `ceil(β·m)`-th nearest same-class validation distance. If the nearest same-class sample is farther than that radius, the input gets the worst rank. | `TEDpp._layer_ref`, `TEDpp._rank` |
| Missing classes (TED++) | Predictions are restricted to the classes present in the validation set. | `TED._predict` |
| Score | PCA on the validation trajectories; the score is the PCA outlier score, the threshold is the `1 - contamination` quantile of the validation scores. | `TED.fit`, `TED.score` |

The two files differ only in how a rank is computed:

| | `ted.py` | `tedpp.py` |
|---|---|---|
| Rank | position of the nearest same-class validation sample | same, but the worst rank if that sample lies outside its tube |
| Prediction | argmax over all classes | argmax over the classes seen in validation |
| Few validation samples | rank noise grows quickly | tube keeps the ranks stable |

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.12, scikit-learn 1.8 and PyOD 3.6. A GPU is optional.

## Usage

### Python API

```python
from torch.utils.data import DataLoader
from tedpp import TEDpp, evaluate          # or: from ted import TED, evaluate

# model: nn.Module mapping a normalised image batch to logits
# val_loader yields (images, labels); test_loader yields (images, anything)
detector = TEDpp(model, device="cuda").fit(val_loader)   # 5 clean images per class

scores = detector.score(test_loader)      # higher = more suspicious
flags = detector.predict(test_loader)     # scores > threshold

metrics = evaluate(detector, clean_loader, poisoned_loader)    # AUC, F1, TPR, FPR
```

Only validation samples that the model classifies correctly are kept.

### Command line

The validation set has one sub-folder per class; the sorted folder names must match the class indices of the model.
Clean and triggered test images are plain image folders (searched recursively).

```bash
# ResNet18 classifier saved as a torchvision state dict (--cifar_stem for the 3x3 CIFAR stem)
python tedpp.py --model resnet18.pth --num_classes 10 --cifar_stem \
    --val_dir data/val --val_per_class 5 --clean_dir data/clean --poison_dir data/poisoned

# the original TED
python ted.py --model resnet18.pth --num_classes 10 --cifar_stem \
    --val_dir data/val --val_per_class 20 --clean_dir data/clean --poison_dir data/poisoned
```

Both print the number of hooked layers and validation samples, then AUC, F1, TPR and FPR.
For any other architecture, build the `nn.Module` yourself and use the Python API.

## Hyperparameters

| Argument | Meaning | Default |
|---|---|---|
| `beta` | neighbour percentile factor `β` that sets the tube radius (TED++ only) | 0.5 |
| `n_components` | PCA rank | 2 |
| `contamination` | tail fraction of validation scores used as the threshold | 0.1 |
| `val_per_class` | validation samples per class (CLI) | all in `--val_dir` |

TED++ needs at least two validation samples per class for the tube radius.

## Repository

```
ted.py                TED detector, evaluation and command line
tedpp.py              TED++ detector (builds on ted.py)
assets/               figure, poster and slides
requirements.txt
```

## Citation

If you use TED++ in your research, please cite:

```bibtex
@inproceedings{le2025ted++,
  title     = {TED++: Submanifold-Aware Backdoor Detection via Layerwise Tubular-Neighbourhood Screening},
  author    = {Le, Nam and Zhang, Leo Yu and Liao, Kewen and Pan, Shirui and Luo, Wei},
  booktitle = {2025 IEEE International Conference on Data Mining (ICDM)},
  pages     = {1350--1359},
  year      = {2025},
  organization = {IEEE}
}
```

TED, which TED++ builds on:

```bibtex
@inproceedings{mo2024robust,
  title     = {Robust Backdoor Detection for Deep Learning via Topological Evolution Dynamics},
  author    = {Mo, Xiaoxing and Zhang, Yechao and Zhang, Leo Yu and Luo, Wei and Sun, Nan and Hu, Shengshan and Gao, Shang and Xiang, Yang},
  booktitle = {IEEE Symposium on Security and Privacy (S\&P)},
  year      = {2024}
}
```
