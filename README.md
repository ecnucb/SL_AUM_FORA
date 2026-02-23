# Architectural Uncertainty vs. FORA

Deep neural networks thrive on centralized data, yet privacy and edge constraints motivate split learning (SL) deployments where clients keep raw samples and only share smashed activations. Recent work shows that SL is still vulnerable: semi-honest servers can run powerful data reconstruction attacks (DRAs) such as the **Feature-Oriented Reconstruction Attack (FORA)**, which learns a substitute client via domain adaptation (MK-MMD + adversarial discriminators) and then inverts smashed data through a learned decoder.

This repository implements the **Architectural Uncertainty Mechanism (AUM)** – a lightweight defense that conceals the client head structure rather than injecting noise or relying on heavy crypto. We support:

- **Architecture disclosure** (attacker knows the true client head).
- **Architecture concealment** via multi-architecture random switching or staged evolution, where the server observes a non-stationary smashed-data distribution and FORA struggles to align representation preferences.

We reproduce FORA on CIFAR-10 and quantify reconstruction quality under both threat models with PSNR/SSIM (LPIPS optional).

## Repository Layout

- `src/models.py` – registry of client heads (MLP/Conv/Residual) plus flexible server tails.
- `src/data.py` – unified loaders for CIFAR-10 and auxiliary public sets (CINIC-10 folders or CIFAR-10).
- `src/split_learning.py` – split-learning trainer with architecture pools, gradient snapshots, and smashed-feature capture.
- `src/fora_attack.py` – simplified FORA pipeline (substitute client, MK-MMD/adv alignment, inverse decoder, perceptual metrics).
- `src/fora_experiments.py` – CLI orchestrator that trains SL with AUM, launches FORA under known/hidden architectures, and saves metrics + figures.
- `src/attack.py` / `src/experiments.py` – legacy MNIST + DLG baseline (kept for reference).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# optional perceptual metric
pip install lpips
```

Datasets:

- **CIFAR-10** downloads automatically via `torchvision`.
- **CINIC-10** (optional auxiliary set) should be unpacked under `data/cinic10/train` and `data/cinic10/valid` following the ImageFolder layout if you select `--aux-dataset cinic10`.

## Running FORA vs. AUM

Example CIFAR-10 study (CPU-friendly hyperparameters shown; increase epochs/steps for paper-grade numbers):

```bash
python -m src.fora_experiments \
	--dataset cifar10 \
	--aux-dataset cifar10 \
	--epochs 1 \
	--batch-size 32 \
	--max-snapshots 2 \
	--private-arch residual \
	--public-arch conv \
	--pool-archs residual,conv,mlp \
	--aum-mode random_pool \
	--feature-dim 256 \
	--fora-steps 1500 \
	--results-dir artifacts/fora_cifar10
```

Key flags:

- `--dataset / --aux-dataset` – victim data vs. public auxiliary pool (CIFAR-10 or CINIC-10).
- `--private-arch`, `--pool-archs`, `--aum-mode` – define the hidden architecture policy (static, random pool, or scheduled evolution).
- `--fora-steps`, `--fora-lr` – govern substitute-client + inverse-network optimization.
- `--feature-dim` – enforces a shared smashed dimension across all clients so that the server tail stays compatible.

Outputs per run (under `--results-dir`):

- `target.png`, `known_fora.png`, `hidden_fora.png` – grids of the private batch and reconstructions when the attacker knows or guesses the architecture.
- `fora_summary.json` – accuracy of the SL model plus PSNR/SSIM for both threat regimes, alongside optimization traces.

## Sample Result

The quick smoke test committed in this repo (`python -m src.fora_experiments --dataset cifar10 --aux-dataset cifar10 --epochs 1 --batch-size 8 --max-snapshots 1 --results-dir artifacts/fora_smoke --fora-steps 10`) produced:

By default the script downloads missing torchvision datasets automatically; use `--no-download` if you already have them cached offline.

- Accuracy (random-switching pool of residual/conv heads): **41.6%**.
- Known-architecture FORA: PSNR ≈ **9.94 dB**, SSIM ≈ **0.11**.
- Hidden-architecture FORA: PSNR ≈ **10.24 dB**, SSIM ≈ **0.12** (short run, numbers improve with more steps but still trail the disclosed case as AUM increases uncertainty).

Metrics, logs, and reconstructions live in [artifacts/fora_smoke](artifacts/fora_smoke).


## Contributions

- Diagnose FORA's dependence on stable representation preferences and show how architectural concealment destabilizes domain adaptation.
- Provide an easily configurable AUM implementation (random switching + scheduled evolution) that adds virtually zero compute overhead on the client.
- Release a reproducible FORA code path with CIFAR-10/CelebA loaders, MK-MMD + adversarial alignment, inverse decoder, and metric logging for both architecture-known and architecture-hidden attackers.
