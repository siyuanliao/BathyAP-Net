# BathyAP-Net

**Bathymetry-Aware Acoustic Propagation Network**

PyTorch implementations of BathyAP-Net and eight related models for multi-azimuth underwater acoustic transmission-loss (TL) prediction.

## Models

### Main model

| Model | Directory |
|---|---|
| BathyAP-Net | [`BathyAP-Net/`](BathyAP-Net/) |

### Ablation variants

| Model | Directory |
|---|---|
| BathyAP-Net-A1 | [`BathyAP-Net-A1/`](BathyAP-Net-A1/) |
| BathyAP-Net-A2 | [`BathyAP-Net-A2/`](BathyAP-Net-A2/) |
| BathyAP-Net-A3 | [`BathyAP-Net-A3/`](BathyAP-Net-A3/) |
| BathyAP-Net-A4 | [`BathyAP-Net-A4/`](BathyAP-Net-A4/) |
| BathyAP-Net-A5 | [`BathyAP-Net-A5/`](BathyAP-Net-A5/) |

### Baseline models

| Model | Python package | Directory |
|---|---|---|
| AGLC-Net | `aglc_net` | [`AGLC-Net/`](AGLC-Net/) |
| MS-DUNet | `ms_dunet` | [`MS-DUNet/`](MS-DUNet/) |
| RC-CNN | `rc_cnn` | [`RC-CNN/`](RC-CNN/) |

## Dataset

The nine projects use the shared dataset. Place the required data files in the `dataset/` directory alongside the model directories. Refer to each model's README for the required filenames and data details.

## Run

Open the directory of the model you want to use, install its dependencies, and follow its README for testing, training, and evaluation commands. AGLC-Net uses a two-stage training procedure and requires its corresponding reference bank.

## Checkpoints

Use `--checkpoint` to select an existing checkpoint. Checkpoint compatibility depends on the model architecture and training configuration. For AGLC-Net, retain the reference bank, normalization metadata, and stage checkpoints. Serialized complete Python model objects are not covered by the state-dictionary compatibility guarantee.

## Citation and license

When using these implementations, please cite the BathyAP-Net manuscript and the original publications of the baseline models. Add the relevant publication details and repository license before public release.
