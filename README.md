# Asymmetric Duos: Sidekicks Improve Uncertainty

<div align="center">

![Asymmetric Duos Concept](assets/duo_illustration.png)

**NeurIPS 2025 (Spotlight)** · [Paper](https://arxiv.org/abs/2505.18636) · [Colab demo](https://colab.research.google.com/github/timgzhou/asymmetric-duos/blob/main/notebooks/asymmetric_duo_demo.ipynb)

</div>

Pair a large model with a much smaller *sidekick*, fit **two temperatures** on held-out data, and average the scaled logits. The duo improves accuracy and uncertainty over the large model alone, at a fraction of the cost of a deep ensemble.

![Performance Comparison](assets/radar.png)

## The method in 20 lines

The method works on logits alone, so any two classifiers with the same label space can be paired. You need held-out logits and labels to fit the temperatures.

```python
import torch, torch.nn.functional as F

def combine(*logits, temps):
    return sum(z / t for z, t in zip(logits, temps)) / len(logits)

def fit_temperatures(*logits, labels):
    """NLL-optimal temperatures for mean_i(logits_i / T_i), fitted on held-out data."""
    log_t = torch.zeros(len(logits), dtype=logits[0].dtype, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(combine(*logits, temps=log_t.exp()), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return log_t.detach().exp()

# z_large, z_small: [N, C] logits on a held-out calibration set; y: [N] labels
T = fit_temperatures(z_large, z_small, labels=y)
probs = combine(z_large_test, z_small_test, temps=T).softmax(-1)   # predictions
uncertainty = 1 - probs.max(-1).values                             # softmax response
```

## Colab demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timgzhou/asymmetric-duos/blob/main/notebooks/asymmetric_duo_demo.ipynb)

[`notebooks/asymmetric_duo_demo.ipynb`](notebooks/asymmetric_duo_demo.ipynb) pairs two off-the-shelf torchvision checkpoints, ViT-B/16 (`IMAGENET1K_V1`) and ResNet-50 (`IMAGENET1K_V1`), on [ImageNetV2](https://github.com/modestyachts/ImageNetV2). It fits all temperatures on 5,000 images and evaluates on the other 5,000. No training is involved, and it runs in about 5 minutes on a free T4:

| | Acc ↑ | NLL ↓ | ECE ↓ | Brier ↓ | AURC ↓ | CP-AUROC ↑ | GFLOPs |
|---|---|---|---|---|---|---|---|
| ResNet-50 (TS) | 63.24 | 1.550 | 3.11 | 0.481 | 13.81 | 85.59 | 4.1 |
| ViT-B/16 (TS) | 69.48 | 1.374 | 5.96 | 0.425 | 12.06 | 84.31 | 17.6 |
| **Asymmetric Duo** | **70.16** | **1.244** | 4.58 | **0.408** | **9.96** | **85.81** | 21.7 |

TS = temperature scaling. ECE, AURC and CP-AUROC are in %.

ImageNetV2 is the default because anyone can download it. To run on the (in-distribution) ImageNet validation set instead, set `DATASET = "imagenet-val"` in the first cell. This needs a Hugging Face account that has accepted the [ImageNet terms](https://huggingface.co/datasets/ILSVRC/imagenet-1k).

---

## Reproducing the paper

The scripts below fine-tune every backbone, save logits, fit temperatures and evaluate single models and duos. Run them from the repository root. They read and write `checkpoints/`, `y-prediction/` and `evaluation/eval_res/` relative to it.

### Installation

```bash
pip install -r requirements.txt
```

### Datasets

`--dataset_name` is one of `caltech256`, `iwildcam` or `imagenet`.
- **Caltech-256** is downloaded by torchvision into `--dataset_dir`. It is split 70/15/15 into train/val/test with a fixed seed (42).
- **iWildCam** is downloaded via the `wilds` package (splits `train`, `id_val`, `id_test`, `ood_test`).
- **ImageNet** uses pretrained ImageNet heads (no fine-tuning). Download the checkpoints with `train/download_imagenet_models.py --backbone_csv <csv>`.

### Configuration

- `configs/<dataset>.yaml` holds training settings (`batch_size`, `num_epochs_lp`, `num_epochs_ff`, `num_workers`, `warmup_epochs`, `grace_period`).
- A **backbone CSV** lists the models, with columns `model_name,source,tv_weights`. `model_name` is a torchvision builder name (e.g. `convnext_base`, `vit_b_16`, `resnet50`) or a timm model name, and `source` is `torchvision` or `timm`.
- A **duo CSV** lists the pairs, with columns `model_large,model_small,gflops_large,gflops_small,gflops_balance`.

### 1. Fine-tune each backbone

```bash
python train/hp_tune.py --model_name convnext_base --dataset_name caltech256 --dataset_dir <data_dir>
```

This runs a Ray Tune search with an ASHA scheduler:
- **Linear probe:** 4 trials, lr ∈ [1e-4, 1e-2].
- **Full fine-tuning:** 12 trials, lr ∈ [1e-6, 3e-4], weight decay ∈ [1e-8, 1e-5], warmup + cosine schedule.
- **Model soup** of the fine-tuning trials.

It writes `checkpoints/<dataset>/{lp,ff,soup}/` and the selected hyperparameters to `checkpoints/<dataset>/optimal_hyperparams_{lp,ff}.csv`.

### 2. Save logits

```bash
python evaluate/1_single_model_prediction.py --model_dir_path checkpoints/caltech256/ff \
    --backbone_csv <backbones.csv> --dataset_name caltech256 --dataset_dir <data_dir>
```

Writes `y-prediction/<dataset>/{val,test}/raw/<model>.csv` and the labels to `.../point_prediction.csv`.

### 3. Fit temperatures on the validation split

```bash
python evaluate/2_temp_scale.py      --prediction_dir_path y-prediction/caltech256/val/raw --dataset_name caltech256
python evaluate/3_duo_temp_scale.py  --prediction_dir_path y-prediction/caltech256/val/raw --dataset_name caltech256 \
    --duo_csv_path <duos.csv>
```

Writes `checkpoints/<dataset>/temperature_single_model.csv` and `temperature_duo.csv`.

### 4. Evaluate

```bash
python evaluate/4_evaluate_predictions.py      --prediction_dir_path y-prediction/caltech256 --dataset_name caltech256 \
    --backbone_csv <backbones.csv>
python evaluate/5_evaluate_duo_predictions.py  --prediction_dir_path y-prediction/caltech256 --dataset_name caltech256 \
    --duo_csv_path <duos.csv>
```

Writes per-model and per-duo metrics to `evaluation/eval_res/`: Acc, F1, NLL, ECE, Brier, CP-AUROC, AURC, E-AURC and selective accuracy at 90–99% coverage. `5_evaluate_duo_predictions.py` reports both the plain logit average and the temperature-weighted duo.

### Baselines

- **Deep ensembles:** `train/make_soup.py` and `evaluate/8_evaluate_deep_ensemble.py`.
- **IVON:** `train/ivon_train.py`.
- **Laplace:** `evaluate/6_laplace.py`.
- **Throughput:** `evaluate/extra_eval_throughput.py`.

## Repository layout

```
notebooks/   Colab demo (start here)
train/       fine-tuning (Ray Tune), soups, IVON, ImageNet checkpoint download
evaluate/    logits -> temperatures -> metrics (numbered in pipeline order)
load_models/ model loading, temperature-scaling and duo wrappers
load_data/   Caltech-256, iWildCam and ImageNet loaders
utils/       metrics and temperature calibration
configs/     per-dataset training settings
```

## Citation

```bibtex
@inproceedings{zhou2025asymmetric,
  title     = {Asymmetric Duos: Sidekicks Improve Uncertainty},
  author    = {Zhou, Tim G. and Shelhamer, Evan and Pleiss, Geoff},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```
