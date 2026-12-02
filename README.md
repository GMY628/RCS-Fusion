<div align="center">

<h1>RCS-Fusion</h1>

<h3>Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion</h3>

<p>Zeyu Wang · Mingyu Ge · Haiyu Song · Haoran Duan</p>

<p><strong>NeurIPS 2026 · Official Code</strong></p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

<img src="assets/fig1-overview.png" width="900" alt="Figure 1 compares spatial-domain supervision and relation-constrained supervision for infrared–visible and medical image fusion.">
<p><sub><strong>Figure 1.</strong> Spatial-domain supervision and the proposed relation-constrained supervision paradigm.</sub></p>

</div>

## Overview

RCS-Fusion learns a relation space for multi-modal image fusion. A learnable feature adapter (LFA) aligns multi-level features from frozen DINOv2 and CLIP and estimates sharedness, dominance, and a coordination radius. A shared token encoder, `G_shr`, decomposes each representation into shared information and a residual. The fusion network learns from three relation losses that preserve shared information, retain complementary cues, and coordinate conflicts between sources.

<div align="center">
  <img src="assets/fig2-method.png" width="900" alt="Figure 2 shows the learnable feature adapter, shared token encoder, and the shared, complementary, and coordination losses.">
  <p><sub><strong>Figure 2.</strong> Feature alignment, relation reasoning, and the three losses used to supervise fusion.</sub></p>
</div>

The released implementation uses the dual-encoder Restormer backbone for infrared–visible and medical image pairs.

## Quick Start

Run the commands from the repository root. The tested GPU environment used Python 3.9.25, PyTorch 2.8.0, torchvision 0.23.0, and CUDA 12.8. Install PyTorch and torchvision for your device, then install the remaining dependencies.

```bash
python -m pip install "transformers==4.57.6" kornia einops pillow numpy
```

### Pretrained weight

| Model | Checkpoint | Training stage |
| --- | --- | --- |
| Dual-encoder Restormer | [weights/fusion_model_transformer.pth](weights/fusion_model_transformer.pth) | Initial 20-epoch warm-up followed by 70 epochs with `10 × JointGrad + 6.5 × Fusionloss` |

The bundled checkpoint comes from the warm-up experiments and can be used for inference or as a starting point for later stages. New runs use the paper's default warm-up objective, `L_intensity + 2 × L_Sobel`.

### Run inference

Provide two folders containing paired images with matching filenames, including extensions. The scripts save one PNG per pair at the original image resolution. Set `--color-source b` to combine the fused luminance with the chroma from source B. Use `--color-source a` when the color image is source A, or omit the flag for grayscale output.

```bash
# Infrared–visible fusion with visible-light chroma
python test_IVF.py --device cuda --checkpoint weights/fusion_model_transformer.pth --source-a test_img/RoadScene/ir --source-b test_img/RoadScene/vi --color-source b --output-dir results/roadscene

# Grayscale CT–MRI fusion
python test_IVF.py --device cuda --checkpoint weights/fusion_model_transformer.pth --source-a test_img/CT_MRI/imageA --source-b test_img/CT_MRI/imageB --output-dir results/ct_mri
```

Supply your own images at the example paths or replace those paths with your data directories. Use `--device cpu` for CPU inference or `--pair-list` to fuse a subset. Inference requires only the FusionNet checkpoint.

## Training

RCS-Fusion alternates between two updates. During the LFA update, the frozen FusionNet generates fused images and the adapter learns from matched and mismatched source pairs. During the FusionNet update, the frozen LFA and `G_shr` define the supervision space.

<div align="center">
  <img src="assets/fig3-training.png" width="900" alt="Figure 3 shows alternating updates for the fusion network and the learnable feature adapter, with source–source and source–fused ranking.">
  <p><sub><strong>Figure 3.</strong> Alternating optimization of FusionNet and LFA.</sub></p>
</div>

### Prepare data and teachers

Place paired training images in `data/MSRS_train/ir` and `data/MSRS_train/vi` or pass `--source-a` and `--source-b`. A `--pair-list` file contains one exact filename per line and applies to all stages of the run. Supply the original split when comparing experimental results. [MSRS dataset](https://github.com/Linfeng-Tang/MSRS)

Training stages that use relation features load `facebook/dinov2-with-registers-base` and `openai/clip-vit-base-patch16` through Hugging Face. To use local copies, pass `--dino-model` and `--clip-model` with the corresponding model directories. Warm-up uses image-domain losses and runs without these teachers.

### Train from scratch

```bash
python train.py --device cuda
```

The default schedule is `warmup → adapter_bootstrap → gshr → adapter_init → alternating`. These defaults include one epoch for LFA bootstrapping and one epoch for `G_shr` pretraining.

| Stage | Default | What it trains | Duration flag |
| --- | ---: | --- | --- |
| `warmup` | 20 epochs | FusionNet with intensity and Sobel losses | `--warmup-epochs` |
| `adapter_bootstrap` | 1 epoch | LFA with source–source ranking | `--bootstrap-epochs` |
| `gshr` | 1 epoch | Shared token encoder with a frozen LFA | `--gshr-epochs` |
| `adapter_init` | 50 epochs | LFA with both ranking losses | `--adapter-init-epochs` |
| `adapter` | 30 epochs | LFA with the current FusionNet frozen | `--adapter-epochs` |
| `fusion` | 20 epochs | FusionNet with relation-constrained supervision | `--fusion-epochs` |
| `alternating` | 5 rounds | One `adapter` stage followed by one `fusion` stage per round | `--rounds` |

Common options include `--batch-size 4`, `--image-size 256`, and `--seed 42`. Fresh models use `--width 64 --depth 4`. A loaded FusionNet uses the architecture stored in its checkpoint.

### Select stages or start from weights

Pass `--stages` to run one or more stages in a specific order. Replace placeholders such as `checkpoints_fusion/RUN` with the actual run directory printed by the training script.

```bash
# Continue warm-up for 80 epochs
python train.py --device cuda --warmup-from weights/fusion_model_transformer.pth --warmup-epochs 80

# Start the relation-training stages from the bundled FusionNet
python train.py --device cuda --stages adapter_bootstrap gshr adapter_init alternating --from-checkpoint weights/fusion_model_transformer.pth

# Run one FusionNet update from a checkpoint with all trained components
python train.py --device cuda --stages fusion --fusion-epochs 20 --from-checkpoint checkpoints_fusion/RUN/adapter_init.pth

# Reuse LFA and G_shr while loading FusionNet from a separate checkpoint
python train.py --device cuda --stages adapter fusion --from-checkpoint checkpoints_fusion/RUN/adapter_init.pth --from-checkpoint weights/fusion_model_transformer.pth
```

Repeat `--from-checkpoint` to combine weights. Later files override the trained components they contain. The runner checks which weights each selected stage needs, starts a fresh optimizer and scheduler for each stage, and saves checkpoints every 10 epochs and at the end of each stage under `checkpoints_fusion/RCS_*`. Use `--output-dir` to change the parent directory.

<details>
<summary>Run standalone stages</summary>

```bash
# Train a source-ranking adapter
python train.py --device cuda --stages adapter_bootstrap --bootstrap-epochs 1

# Train G_shr with a frozen adapter
python train.py --device cuda --stages gshr --gshr-epochs 1 --from-checkpoint checkpoints_fusion/BOOTSTRAP_RUN/adapter_bootstrap.pth

# Initialize LFA with G_shr and the bundled FusionNet
python train.py --device cuda --stages adapter_init --adapter-init-epochs 50 --from-checkpoint checkpoints_fusion/GSHR_RUN/gshr.pth --from-checkpoint weights/fusion_model_transformer.pth

# Run a standalone LFA update
python train.py --device cuda --stages adapter --adapter-epochs 30 --from-checkpoint checkpoints_fusion/RUN/adapter_init.pth

# Run five alternating rounds
python train.py --device cuda --stages alternating --rounds 5 --from-checkpoint checkpoints_fusion/RUN/adapter_init.pth

# Train and save G_shr as a separate file
python train_shared_encoder.py --device cuda --adapter-checkpoint checkpoints_fusion/BOOTSTRAP_RUN/adapter_bootstrap.pth --epochs 1 --output checkpoints/shared_encoder/gshr.pth
```

</details>

Use `python train.py --help`, `python train_shared_encoder.py --help`, or `python test_IVF.py --help` for the complete argument list.

## Citation

If you use this code in your research, please cite the paper.

```bibtex
@inproceedings{wang2026rcsfusion,
  title     = {Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion},
  author    = {Wang, Zeyu and Ge, Mingyu and Song, Haiyu and Duan, Haoran},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
