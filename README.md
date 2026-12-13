# Input-Level Backdoor Detection for Pretrained Contrastive Vision Encoders via Reference-Frame Transformations

BUTTERFLY screens the inputs of a third-party contrastive vision encoder for backdoor triggers. It needs only the
encoder and about **20 clean reference images**: no pretraining data, no labels, no knowledge of the attack.

Instead of reading the encoder in one fixed frame, BUTTERFLY slightly *probes* it and measures how each input's
layerwise neighbourhood to the clean references responds. Clean inputs stay close to the clean response profiles;
triggered inputs drift away from them under the probe.

## Method

<p align="center">
  <img src="assets/butterfly_pipeline.png" alt="Overview of BUTTERFLY" width="100%">
</p>

*Overview of BUTTERFLY.* Given a possibly backdoored encoder and a small clean reference set (Stage 1), BUTTERFLY constructs a clean-preserving probed encoder (Stage 2), extracts hooked layer features (Stage 3), forms layerwise nearest-neighbour response profiles (Stage 4), and scores off-subspace deviations from the clean profile against a threshold (Stage 5). Triggered inputs show amplified response drift under the probe, while clean inputs remain stable.

| Step | What happens | Code |
|---|---|---|
| Probe | Scale the gain parameters of the largest output-side suffix of probe sites by `α`, keeping the clean-reference cosine neighbourhoods (`K_ovl` neighbours) at least `ω` overlapping. | `select_probe` |
| Profile | Hook a fraction of the layers; for each, keep the `q` smallest distances from the input's activation to the reference activations. | `Butterfly.profiles` |
| Score | PCA fitted on the reference profiles; score is the reconstruction residual; threshold is the `1 - ρ` quantile of the reference scores. | `Butterfly.fit`, `Butterfly.score` |

The two files differ only in the probe site (the control that is scaled) and which layers are hooked:

| | `butterfly_resnet.py` | `butterfly_vit.py` |
|---|---|---|
| Encoder | ResNet18 (any BatchNorm CNN) | torchvision ViT-B/16 |
| Probe site | BatchNorm affine parameters (γ, β) | Residual-branch output projections (attention `out_proj`, second MLP linear) |
| Hooked layers | evenly spaced leaf modules (`ratio` = 0.2) | transformer blocks (`ratio` = 0.5) plus the final embedding |

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.7, scikit-learn 1.6 and PyOD 2.0. A GPU is optional.

## Usage

### Python API

```python
from torch.utils.data import DataLoader
from butterfly_resnet import Butterfly, evaluate      # or: from butterfly_vit import ...

# encoder: nn.Module mapping a normalised image batch to embeddings
# ref_loader / test_loader yield (images, anything) batches
detector = Butterfly(encoder, device="cuda").fit(ref_loader)   # ~20 clean reference images

scores = detector.score(test_loader)      # higher = more suspicious
flags = detector.predict(test_loader)     # scores > threshold

metrics = evaluate(detector, clean_loader, poisoned_loader)    # AUC, F1, TPR, FPR
```

`Butterfly(..., use_probe=False)` runs the path-only ablation (no encoder perturbation).

### Command line

Reference, clean and triggered images are plain image folders (searched recursively).

```bash
# ResNet18 backbone saved as a torchvision state dict (--cifar_stem for the 3x3 CIFAR stem)
python butterfly_resnet.py --encoder resnet18.pth --cifar_stem \
    --ref_dir data/ref --clean_dir data/clean --poison_dir data/poisoned

# ViT-B/16 backbone saved as a torchvision state dict
python butterfly_vit.py --encoder vit_b16.pth \
    --ref_dir data/ref --clean_dir data/clean --poison_dir data/poisoned
```

Both print the probe that was selected, then AUC, F1, TPR and FPR.
For a differently structured checkpoint (for example a SimCLR wrapper), build the `nn.Module` yourself and use the Python API.

## Hyperparameters

One fixed setting is used across attacks and datasets.

| Argument | Meaning | Default |
|---|---|---|
| `alpha` | probe gain `α` | 2.0 |
| `omega` | clean-neighbourhood overlap threshold `ω` | 0.5 |
| `k_ovl` | neighbours used for the overlap score `K_ovl` | 10 |
| `q` | nearest-neighbour distances kept per hooked layer | 1 |
| `n_components` | PCA rank `P` | 2 |
| `rho` | tail fraction used for the threshold `ρ` | 0.05 |
| `ratio` | fraction of layers hooked | 0.2 (ResNet), 0.5 (ViT) |

`omega` was tuned for the reference-set size used in the paper; it may need retuning if that size changes.

## Using another architecture

The probe needs a *control* that satisfies four admissibility requirements from the paper:

- **P1 gain-only:** it rescales a learned contribution without changing learned directions.
- **P2 normalisation-persistent:** the scaling is not absorbed by a following normalisation.
- **P3 depth-propagating:** the change reaches later hooked layers.
- **P4 non-saturating:** the response stays graded rather than clipped.

BatchNorm affine parameters (CNNs) and residual-branch output projections (transformers) satisfy them.
To support a new family, implement `*_sites`, `amplify` and the layer hooks of one of the two files for your control.

## Repository

```
butterfly_resnet.py   BUTTERFLY for BatchNorm / ResNet encoders
butterfly_vit.py      BUTTERFLY for ViT-B/16 encoders
assets/               figures used in this README
requirements.txt
```

## Citation

```bibtex
@inproceedings{le2027butterfly,
  title     = {Input-Level Backdoor Detection for Pretrained Contrastive Vision Encoders via Reference-Frame Transformations},
  author    = {Le, Nam Hai and Zhang, Leo Yu and Liao, Kewen and Tao, Guanhong and Luo, Wei},
  booktitle = {22nd ACM Asia Conference on Computer and Communications Security (ASIA CCS '27)},
  year      = {2027},
  doi       = {10.1145/3862624.3872477}
}
```
