<h1 align="center">
   N&nbsp;O&nbsp;｜&nbsp;M&nbsp;⬢&nbsp;D&nbsp;A&nbsp;L&nbsp;I&nbsp;T&nbsp;Y&nbsp;｜&nbsp;L&nbsp;E&nbsp;F&nbsp;T&nbsp;｜&nbsp;B&nbsp;E&nbsp;H&nbsp;I&nbsp;N&nbsp;D
</h1>


<div align="center">

[![](https://img.shields.io/github/stars/Quanato607/AdaMM)](https://github.com/Quanato607/AdaMM)
[![](https://img.shields.io/github/forks/Quanato607/AdaMM)](https://github.com/Quanato607/AdaMM)
[![](https://img.shields.io/badge/project-page-red.svg)](https://github.com/Quanato607/AdaMM)
[![](https://img.shields.io/badge/arXiv-2509.15017-green.svg)](https://arxiv.org/abs/2509.15017)
</div>



<div align="center">
<img src="https://github.com/Quanato607/MST-KDNet/blob/main/imgs/implementation.gif" width="90%">
</div>

> <p align="center"><b>Visualization for Implementation on Software.</b></p>

## ⬢ Related Works

<p align="center">
  <img src="./imgs/fig5.png" alt="Figure 3" width="90%">
</p>
<p align="center">
  <img src="./imgs/fig6.png" alt="Figure 3" width="90%">
</p>

> (a) **Data Generation** — Synthesizes missing modalities to form a complete four-channel input.  
> (b) **Feature Generation** — Hallucinates modality-specific features when inputs are absent.  
> (c) **Sample Retrieval** — Uses modality-matched cases to replace missing scans.  
> (d) **Robustness Enhancement** — Applies random modality dropout for direct segmentation from available scans.  
> (e) **Multi-task Learning** — Reconstructs missing modalities while outputting the segmentation mask.  
> (f) **Knowledge Distillation** — Teacher guides student via feature and prediction alignment under missing inputs.

## 🧗Proposed method
<br><br>
![](./imgs/fig1.png)
<br><br>

> **Framework overview**  (A) **Missing-modality Sampling** — Generates 15 MRI modality combinations and leverages an Adapter Bank to compensate for absent inputs.  (B) **Knowledge-distillation Training** — Incorporates **BBDM**, **GARM**, and **LGRM**, with **GARM** applied exclusively to the student branch.

## ⬢ Requirements

To install requirements:

```setup
pip install -r requirements.txt
```

## ⬢ Training

This is a **revised implementation**. The changes to graph layout, residual
fusion, losses, training and preprocessing can change predictions. These
updates do not validate or regenerate the published scores. To reproduce an
earlier run, use its original commit, preprocessing, split and weights.

Use separate `train/`, `val/` and `test/` directories. Validation selects
the student by mean Dice over all 15 masks and WT, TC and ET. Training never
reads test images. The two CLI commands share mask ordering, region metrics,
presence gating and evaluation mode. Use a fresh output directory for each
training run. To resume an interrupted run, repeat its command with `--resume`.

```bash
python train_adamm_divide.py --config configs/brats.yml \
  --data-root /path/to/BraTS2024 --output-dir runs/brats24
```

Inputs must be aligned 1 mm isotropic NIfTI images. The BraTS 2024 and 2018
configurations use 160 × 192 × 168 crops. Smaller axes are padded centrally
with zeros to preserve spacing. Training applies random cropping, flips and
shape-preserving rotations, followed by per-channel min-max normalization.
Validation and testing use deterministic center crops. A constant channel
becomes zero. Use the original crop size when loading a checkpoint trained
on a different grid.

* BraTS 2024 GLI uses tissue IDs 1, 2 and 3. Resection cavity 4 is excluded.
* `configs/brats2018.yml` expects Brats-prefixed subject directories with
  `<subject>_{flair,t1,t1ce,t2,seg}.nii.gz` and tissue IDs 1, 2 and 4.
  FeTS uses these same suffixes and tissue IDs with FeTS-prefixed folders.
* Other datasets require an independently checked channel and label mapping.

### Training objective

The three training weights follow Eq. 20 in the order prediction MSE,
BBDM, LGRM. Use `--loss-weights 1 1 1`, `0.5 1 1`, `1 0.5 1` or
`1 1 0.5` in separate runs. These are training settings. Changing them
at inference cannot reproduce an ablation.

GSME takes the fused encoder feature, bottleneck content and first decoder
projection on a shared grid. These are the implementation choices for the
three feature names in Eq. 1. For each case we form the three cross-layer
Gram products, dividing each by its spatial voxel count. We sum squared
teacher/student differences, divide by four and average over cases.
The style coefficient is applied once. The discriminator sees the teacher
decoder input and the corresponding student feature after GARM for missing
modalities. Its optimizer persists across batches. LGRM adds the two
per-case weighted soft Dice losses (one minus soft Dice with a stabilized denominator) and
the presence BCE losses. The auxiliary head uses a 3×3×3 convolution,
batch normalization, ReLU, a 1×1×1 convolution, global pooling and sigmoid.
The fourth background channel is excluded from the three-tissue objective.

The defaults `style_weight=1`, `adversarial_weight=0.0002` and the choices
above specify this revision. Checkpoints store the training configuration
and split fingerprints. They are not evidence of the historical run settings.
Use `python -m pytest -q tests` for the CPU regression tests.

<p align="center">
  <img src="./imgs/fig2.png" alt="Figure 3" width="100%">
</p>

> **Graph-guided Adaptive Refinement Module** - **Stage 0 – Graph–node Alignment** — Establishes consistent correspondence between nodes across modality-specific and shared graphs.   - **Stage 1 – Cross-graph Enhancement** — Facilitates mutual information exchange to enrich node representations.   - **Stage 2 – Graph Refinement & Feature Reprojection** — Progressively refines node embeddings and projects them back to the feature space for downstream processing.

## ⬢ Evaluation

Evaluate a trained student checkpoint on the `test/` split:

```bash
python eval.py \
  --config configs/brats.yml \
  --checkpoint /path/to/model_best.pth \
  --data-root /path/to/BraTS2024 \
  --output eval_results.csv
```

For FeTS, use `--config configs/fets.yml` and its dataset root. The root must
contain `test/BraTS*/` (BraTS) or `test/FeTS*/` (FeTS) patient folders; no training
split is required. Each folder contains `<patient>-{t2f,t1n,t1c,t2w,seg}.nii.gz`
for BraTS, or `<patient>_{flair,t1,t1ce,t2,seg}.nii.gz` for FeTS. If `--data-root`
is omitted, the script uses `path_to_data` from the config.

The checkpoint is required: use a trusted checkpoint produced by training
(the `model_missing` weights), or an exported student state dictionary. The
script uses the revised AdaMM architecture and loads weights strictly; it
does not fall back to random weights when a checkpoint is missing or incompatible.

By default, all 15 nonempty modality combinations are evaluated. `--masks 1111`
evaluates only the full-modality input; `--masks 0001 1111` evaluates T2 and all
modalities. Bits follow the **config channel order**: `t2f, t1n, t1c, t2w`
for BraTS and `flair, t1, t1ce, t2` for FeTS (FLAIR, T1, T1ce, T2).
Use `--device cpu` or `--device cuda:0` to select a device (default: CUDA when
available, otherwise CPU). `--batch-size` defaults to 1 and `--num-workers` to 0.
Run `python eval.py --help` for all options.

### Graph attention and threshold sweeps

For missing modalities, the graph module uses the directed mask
`A = (cosine(G_g, G_c) > tau)` for the two initial attention calls.
The joint pass uses the symmetrized block adjacency from Section 3.2.4.
Positive edge weights multiply the unnormalized attention weights, so a
half-weight edge contributes half as much as a unit edge at equal logits.
The raw threshold mask is preserved. The training configurations default
to `isolated_node_policy: self`, an explicit fallback for rows without
neighbors. Only the isolated node's own feature is used in that case.
This keeps a gradient path but cannot create cross-node evidence. Choose
`--isolated-node-policy zero` to use strict zero messages for isolated rows.
Full-modality inference bypasses this module. The graph projection now
transposes the node and channel axes, preserving anchor identity. The residual
sum and reprojected features are transformed separately before fusion.

Set `graph_threshold` in YAML or pass `--graph-threshold` to the evaluator.
The default is 0.8. Evaluation prefers an explicit CLI setting, then the
checkpoint setting, then the configuration file. The optional graph CSV
counts edges and isolated rows **before** any fallback. An empty raw graph
at all thresholds cannot demonstrate a threshold effect. Use a
different output file for each run.

```bash
for tau in 0.3 0.5 0.7 0.8 0.9; do
  python eval.py --checkpoint /path/to/model_best.pth --data-root /path/to/BraTS2024 \
    --graph-threshold "$tau" --graph-stats "graph_$tau.csv" --output "eval_tau_$tau.csv"
done
```

Earlier public versions passed adjacency to the attention layer but did not
apply it. Existing state dictionaries keep their parameter names and shapes,
but predictions can change. Equal masks will give equal outputs for fixed
inputs and weights in deterministic evaluation. The synthetic regression
tests check this implementation and do not reproduce the published ablation.

Evaluation uses `model.eval()` and inference mode, without updating weights or
BatchNorm statistics. It retains the dataset's normalization and center crop
(`inputshape`), and the existing `> 0.5` lesion-presence gate and segmentation
threshold. CSV rows report the patient count and per-patient mean/population
standard deviation of Dice, HD95, Sensitivity and IoU for WT/TC/ET. Overlap
metrics use Eq. 21 without additive smoothing. For a zero denominator we retain
the previous score of 1: both masks empty for Dice and IoU, or an empty
reference for sensitivity (even with false positives). These cases are included
in the mean. The same policy applies during validation and checkpoint selection. HD95 uses `binary.py` with unit voxel spacing: both masks empty
gives 0, and exactly one empty gives **373.13**, as described below. This standalone evaluator freezes
BatchNorm and disables dropout. Historical training-mode scores can differ.

<br><br>
![](./imgs/fig4.png)
<br><br>

> **Lesion-Presence-Guided Reliability Module** — The voxel-level MSE compares teacher and student predictions. BCE compares the three predicted tissue-presence probabilities with the corresponding ground-truth presence labels.

## ⬢ Special Handling of HD95 in Brain Tumor Segmentation

HD95 uses distances between predicted and reference boundaries. If either
mask is empty, there is no boundary to measure. The following conventions
give different scores in these cases. This repository uses Strategy 3.

### Strategy 1: HD95 = 0 when only one map contains lesions
When only the prediction or the label map contains lesions, set **HD95** to `0`.  
This strategy treats the absence of a common boundary as “optimal”, directly assigning HD95 = 0. We argue that it grossly underestimates segmentation error: when one map contains lesions and the other does not, the model clearly produces false positives or false negatives, yet is erroneously rated best. This approach often drives HD95 to trend inversely with **Dice**, especially in the **BraTS** dataset, where the WT, TC, and ET regions may legitimately contain no lesions, thereby misleading model assessment.

### Strategy 2: Conditional assignment (373.13 or 0)
When the label map lacks lesions but the prediction map contains lesions, set **HD95** to `373.13`; otherwise, set it to `0`.
Compared with Strategy 1, this method prevents some misjudgments, but a notable bias remains: when the prediction map lacks lesions and the label map contains lesions (i.e., a miss), HD95 is still zero and therefore fails to capture the severity of the error. This asymmetric treatment continues to distort the metric and lowers evaluation accuracy.

### Strategy 3: Fixed penalty for exactly one empty mask

The evaluation path in `train_adamm_divide.py` uses `binary.hd95` for each region.
Two empty masks return 0. If exactly one mask is empty, the result is 373.13 mm.
This fixed penalty approximates the diagonal of a 240 × 240 × 155 volume at 1 mm spacing.
It does not adapt to other image sizes. For two nonempty masks, even when disjoint,
the code computes the 95th percentile of the pooled distances in both directions.

### Evaluation compatibility

For nonempty references, sensitivity is `TP / (TP + FN)`. Commit `73f1b9d`
used +1 smoothing for Dice, IoU and sensitivity. Results from that version
can differ, especially for small lesions. Earlier versions passed the reference and prediction
in reverse order, yielding smoothed precision. Recompute affected scores from
the predictions and reference masks before comparing results. Also, the
combined `utils.measure_scores` helper previously reused WT for TC and ET HD95.
The separate `measure_hd95` path used by the evaluation script already selected
the corresponding region.

## ⬢ Diversity of Adapters

<p align="center">
  <img src="./imgs/fig10.png" alt="Figure 3" width="90%">
</p>

> **Cosine similarity heatmaps of adapter parameters** — Each four-digit code denotes available modalities in the order **[T1, T1Gd, T2, FLAIR]** (1 = present, 0 = absent). **(a–c)** 1st–3rd encoder adapters, **(d–f)** 1st–3rd decoder adapters. Deeper adapters exhibit higher inter-configuration similarity, suggesting convergence toward consistent full-modality feature approximation while preserving clear modality-combination specificity.

## ⬢ Results of Performance

<p align="center">
  <img src="./imgs/fig9.png" alt="Figure 3" width="90%">
</p>

> **Scatter plots of model performance vs. parameter count** — Across four evaluation metrics: (a) **Dice (%)**, (b) **HD95 (mm)**, (c) **IoU (%)**, and (d) **Sensitivity (%)**. The proposed method (**Ours**) is highlighted in red.

## ⬢ Results of Comparision Experiment

<p align="center">
  <img src="./imgs/fig8.png" alt="Figure 3" width="90%">
</p>

> **Qualitative comparison on the BraTS 2024 dataset** — Visualization of a randomly selected sample from the BraTS 2024 dataset, showing segmentation results under different modality-missing combinations across three axial views. The corresponding multimodal MRI sequences and ground truth are presented alongside model outputs. **Dice** and **HD95** metrics are provided for each model–combination pair. Our model (**Ours**) achieves superior segmentation accuracy and edge-control, with higher Dice scores and lower HD95 values across various missing-modality scenarios.  
**Color legend:** WT = red + yellow + green, TC = red + yellow, ET = red.

## ⬢ Results of Ablation Experiment

<p align="center">
  <img src="./imgs/fig7.png" alt="Figure 3" width="90%">
</p>

> **Qualitative ablation study on the BraTS 2024 dataset** — Input images and ground-truth masks are shown for four modality configurations (**T1**, **T1+T1Gd+T2+FLAIR**, **T1Gd+T2**, and **T1+T1Gd+T2**). From left to right, the remaining columns display segmentation outputs and prediction heatmaps from models **without BBDM**, **without GARM**, **without LGRM**, and **with the complete model**. **Dice** scores for WT, TC, and ET are reported.

