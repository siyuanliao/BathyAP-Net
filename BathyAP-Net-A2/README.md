# BathyAP-Net-A2 (w/o DPF)

Bathymetry-Aware Acoustic Propagation Network (BathyAP-Net) — ablation variant A2 (BathyAP-Net-A2).

DPF is replaced by a minimal global-context and coordinate adapter. Center-ray bathymetry sampling supplies the decoder geometry; no learned directional terrain sampling or FiLM is used.

Default parameter count: 19,752,572. Model: `bathyap_net_a2/model.py` (`BathyAPNetA2`). See [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup and data

Use Python 3.10+ and an appropriate PyTorch installation. Run commands from this model directory. Place the six `_r2.npy` files in the shared `../dataset/` directory (see [dataset specification](../README.md#dataset)).

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Training

Training objective: Water-column masked MSE (normalized TL). Validation and checkpoint selection use water-column RMSE in dB. The original training configuration is retained. Adjust the Slurm environment to the local cluster.

```bash
python train.py --epochs 150 --batch-size 4 --data-dir ../dataset
sbatch run-bathyap-net-a2-2gpu.sh
```

## Test evaluation

The evaluator exports per-sample MAE/RMSE in dB using the common water-column mask. JSON aggregate errors are grid-point-weighted, whereas manuscript sample means are computed from the per-sample arrays.

```bash
python evaluate.py --split test --full-split
python evaluate.py --split test --subset --sample-ids 17424
```

The default checkpoint is `runs/bathyap_net_a2/best.pt`. For existing state-dictionary weights, use `--checkpoint /path/to/best.pt` or copy the matching checkpoint into this directory. The former `MAP-Net-A2` identity and the historical model identity are accepted for compatibility with existing state-dictionary checkpoints. Only load trusted checkpoints.
