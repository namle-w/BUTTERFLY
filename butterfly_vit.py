"""BUTTERFLY for ViT-B/16 encoders (residual-branch probe).

Same detector as ``butterfly_resnet.py`` with the ViT instantiation of the probe:

  1. *clean-preserving probe*: the residual-branch output projections of the
     largest output-side suffix of transformer blocks (attention ``out_proj`` and
     the second MLP linear, weight and bias) are scaled by ``alpha``, subject to the
     clean reference neighbourhoods being preserved (overlap >= ``omega``). The
     scaling acts after LayerNorm and is written into the residual stream, so it is
     neither normalised away nor lost with depth;
  2. every input is described by a *layerwise nearest-neighbour distance profile*
     of the probed encoder, read from block outputs and the final embedding;
  3. the profile is scored by its PCA reconstruction residual against the clean
     reference profiles, with a threshold calibrated on the reference scores.

Python API::

    det = Butterfly(encoder, device="cuda").fit(ref_loader)   # ref_loader: ~20 clean images
    scores = det.score(test_loader)                           # higher = more suspicious
    flags = det.predict(test_loader)                          # bool, scores > threshold

Command line (a torchvision ViT-B/16 state dict; see ``--help``)::

    python butterfly_vit.py --encoder vit_b16.pth \
        --ref_dir data/ref --clean_dir data/clean --poison_dir data/poisoned
"""
import argparse
import copy
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyod.models.pca import PCA
from sklearn import metrics
from torch.utils.data import DataLoader, Dataset


# --------------------------------------------------------------------------- #
# 1. Clean-preserving residual-branch probe
# --------------------------------------------------------------------------- #
def block_sites(encoder: nn.Module) -> List[int]:
    """Transformer block indices ordered from the output side to the input side."""
    return list(range(len(encoder.encoder.layers)))[::-1]


def amplify(encoder: nn.Module, blocks: List[int], alpha: float) -> nn.Module:
    """Return a copy of ``encoder`` with the residual-branch projections of ``blocks`` scaled by ``alpha``."""
    probed = copy.deepcopy(encoder).eval()
    for i in blocks:
        blk = probed.encoder.layers[i]
        for lin in (blk.self_attention.out_proj, blk.mlp[3]):
            lin.weight.data.mul_(alpha)
            if lin.bias is not None:
                lin.bias.data.mul_(alpha)
    return probed


@torch.no_grad()
def embed(encoder: nn.Module, loader: DataLoader, device) -> torch.Tensor:
    """L2-normalised final embeddings of every image in ``loader``."""
    out = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        z = encoder(x.to(device))
        out.append(F.normalize(torch.flatten(z, 1), dim=1).cpu())
    return torch.cat(out)


def knn_index(emb: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k most cosine-similar other samples (self excluded)."""
    sim = emb @ emb.t()
    sim.fill_diagonal_(-float("inf"))
    return sim.topk(k, dim=1).indices


def neighbourhood_overlap(idx_a: torch.Tensor, idx_b: torch.Tensor) -> float:
    """Mean fraction of shared neighbours between two kNN index tensors of shape (N, K)."""
    n, k = idx_a.shape
    a = torch.zeros(n, n, dtype=torch.bool).scatter_(1, idx_a, True)
    b = torch.zeros(n, n, dtype=torch.bool).scatter_(1, idx_b, True)
    return ((a & b).sum(1).float() / k).mean().item()


@torch.no_grad()
def select_probe(encoder: nn.Module, ref_loader: DataLoader, device, alpha: float = 2.0,
                 omega: float = 0.5, k_ovl: int = 10, verbose: bool = False
                 ) -> Tuple[nn.Module, List[int], List[float]]:
    """Choose the largest block suffix whose clean-reference neighbourhood overlap stays >= ``omega``.

    Returns ``(probed_encoder, selected_blocks, overlaps)``. If no suffix satisfies the
    constraint the original encoder is returned (no probing).
    """
    encoder = encoder.to(device).eval()
    sites = block_sites(encoder)
    base = embed(encoder, ref_loader, device)
    if base.shape[0] < 2:
        return encoder, [], []
    k = max(1, min(k_ovl, base.shape[0] - 1))
    idx0 = knn_index(base, k)

    overlaps, best = [], 0
    for m in range(1, len(sites) + 1):
        probed = amplify(encoder, sites[:m], alpha)
        ovl = neighbourhood_overlap(idx0, knn_index(embed(probed, ref_loader, device), k))
        overlaps.append(ovl)
        if verbose:
            print(f"[probe] suffix={m:02d}/{len(sites)} overlap={ovl:.3f} ok={ovl >= omega}")
        if ovl >= omega:
            best = m
    if best == 0:
        return encoder, [], overlaps
    return amplify(encoder, sites[:best], alpha), sites[:best], overlaps


# --------------------------------------------------------------------------- #
# 2. Layerwise nearest-neighbour distance profile
# --------------------------------------------------------------------------- #
def hooked_blocks(encoder: nn.Module, ratio: float) -> List[int]:
    """Evenly spaced fraction ``ratio`` of the transformer blocks, counted from the output side."""
    n = len(encoder.encoder.layers)
    k = max(1, int(n * ratio))
    keep = {round(i * n / k) for i in range(k)}
    return [n - 1 - i for i in range(n) if i in keep]


class _Recorder:
    """Forward hooks on the selected blocks and on the final embedding."""

    def __init__(self, model: nn.Module, blocks: List[int]):
        self.acts: Dict[str, torch.Tensor] = {}
        self.names = [f"block.{i}" for i in blocks] + ["output"]
        self.handles = [model.encoder.layers[i].register_forward_hook(self._hook(f"block.{i}"))
                        for i in blocks]
        self.handles.append(model.register_forward_hook(self._hook("output")))

    def _hook(self, name):
        def fn(_, __, out):
            out = out[0] if isinstance(out, (tuple, list)) else out
            self.acts[name] = out.detach().flatten(1).float()
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


def _smallest(dist: torch.Tensor, q: int) -> torch.Tensor:
    return dist.topk(q, dim=1, largest=False).values


# --------------------------------------------------------------------------- #
# 3. Detector
# --------------------------------------------------------------------------- #
class Butterfly:
    """Fit on ~20 clean reference images; score arbitrary inputs.

    Args:
        encoder: torchvision ``vit_b_16`` backbone (classification head removed).
        alpha, omega, k_ovl: probe gain, overlap threshold and neighbour count for probe selection.
        ratio: fraction of transformer blocks that are hooked (the final embedding is always hooked).
        q: nearest-neighbour distances kept per hooked layer.
        n_components: PCA rank P.
        rho: tail fraction of reference scores used as the detection threshold.
        use_probe: set False for the path-only ablation (no encoder perturbation).
    """

    def __init__(self, encoder: nn.Module, device="cuda", alpha: float = 2.0, omega: float = 0.5,
                 k_ovl: int = 10, ratio: float = 0.5, q: int = 1, n_components: int = 2,
                 rho: float = 0.05, use_probe: bool = True):
        self.base = encoder.to(device).eval()
        self.device = device
        self.alpha, self.omega, self.k_ovl = alpha, omega, k_ovl
        self.ratio, self.q, self.n_components, self.rho = ratio, q, n_components, rho
        self.use_probe = use_probe
        self.encoder: nn.Module = self.base
        self.sites: List[int] = []

    @torch.no_grad()
    def fit(self, ref_loader: DataLoader, verbose: bool = False) -> "Butterfly":
        if self.use_probe:
            self.encoder, self.sites, _ = select_probe(
                self.base, ref_loader, self.device, self.alpha, self.omega, self.k_ovl, verbose)
        self.blocks = hooked_blocks(self.encoder, self.ratio)

        rec = _Recorder(self.encoder, self.blocks)
        self.layers = rec.names
        chunks: Dict[str, List[torch.Tensor]] = {n: [] for n in self.layers}
        for batch in ref_loader:
            self.encoder(batch[0].to(self.device))
            for n in self.layers:
                chunks[n].append(rec.acts[n])
        rec.remove()
        self.ref_acts = {n: torch.cat(v) for n, v in chunks.items()}

        cols = []
        for n in self.layers:
            d = self._cdist(self.ref_acts[n], self.ref_acts[n])
            d.fill_diagonal_(float("inf"))  # a reference sample is not its own neighbour
            cols.append(_smallest(d, self.q))
        profiles = torch.cat(cols, 1).cpu().numpy()
        self.pca = PCA(contamination=self.rho, n_components=min(self.n_components, profiles.shape[1]))
        self.pca.fit(profiles)
        return self

    @staticmethod
    def _cdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")

    @torch.no_grad()
    def profiles(self, loader: DataLoader) -> np.ndarray:
        """Layerwise nearest-neighbour distance profiles, shape (N, n_layers * q)."""
        rec = _Recorder(self.encoder, self.blocks)
        out = []
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            self.encoder(x.to(self.device))
            out.append(torch.cat([_smallest(self._cdist(rec.acts[n], self.ref_acts[n]), self.q)
                                  for n in self.layers], 1).cpu())
        rec.remove()
        return torch.cat(out).numpy()

    def score(self, loader: DataLoader) -> np.ndarray:
        """PCA reconstruction-residual score per input (higher = more suspicious)."""
        return self.pca.decision_function(self.profiles(loader))

    @property
    def threshold(self) -> float:
        return float(self.pca.threshold_)

    def predict(self, loader: DataLoader) -> np.ndarray:
        return self.score(loader) > self.threshold


def evaluate(detector: Butterfly, clean_loader: DataLoader, poison_loader: DataLoader) -> Dict[str, float]:
    """AUC / F1 / TPR / FPR on a balanced mix of clean and triggered inputs."""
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


def load_vit_encoder(path: str) -> nn.Module:
    """torchvision ``vit_b_16`` backbone from a checkpoint (``visual.`` key prefix and heads are dropped)."""
    from torchvision.models import vit_b_16
    net = vit_b_16(weights=None)
    net.heads = nn.Identity()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", "", 1).replace("visual.", "", 1): v for k, v in state.items()
             if not k.startswith(("heads.", "head.", "fc.", "classifier."))}
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] missing={missing[:4]} unexpected={unexpected[:4]}")
    return net.eval()


def main():
    p = argparse.ArgumentParser(description="BUTTERFLY detection for a ViT-B/16 encoder.")
    p.add_argument("--encoder", required=True, help="state dict of a torchvision ViT-B/16 backbone")
    p.add_argument("--ref_dir", required=True, help="~20 clean reference images")
    p.add_argument("--clean_dir", required=True, help="clean test images")
    p.add_argument("--poison_dir", required=True, help="triggered test images")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--mean", type=float, nargs=3, default=(0.485, 0.456, 0.406))
    p.add_argument("--std", type=float, nargs=3, default=(0.229, 0.224, 0.225))
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--omega", type=float, default=0.5)
    p.add_argument("--k_ovl", type=int, default=10)
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--q", type=int, default=1)
    p.add_argument("--components", type=int, default=2)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--no_probe", action="store_true", help="path-only ablation")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=21)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = lambda d: DataLoader(_ImageDir(d, args.image_size, args.mean, args.std),
                                  batch_size=args.batch_size, shuffle=False)
    det = Butterfly(load_vit_encoder(args.encoder), device, args.alpha, args.omega, args.k_ovl,
                    args.ratio, args.q, args.components, args.rho, not args.no_probe)
    det.fit(loader(args.ref_dir), verbose=True)
    print(f"probe: {len(det.sites)} blocks scaled by {args.alpha}; hooked layers: {det.layers}")
    for k, v in evaluate(det, loader(args.clean_dir), loader(args.poison_dir)).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
