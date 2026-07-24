# Two-Phase Adversarial Training in a Hybrid CNN+ViT Clothes-Changing Re-ID Backbone: A PRCC Case Study

*Internal experiment report, written in the results-first storytelling structure. All
numbers are copied verbatim from one training log (`configs/hybrid_cnn_vit_add_cels_cal.yaml`,
`DATA.DATASET=prcc`, 60 epochs, single GPU) — see `paper/scripts/log_data.py` for the
transcription and `paper/scripts/plot_results.py` for the two figures. All formulas are
copied from the executed source files, cited by path. Nothing below is estimated,
simulated, or carried over from unrelated literature.*

## Abstract

We report one full training run of the hybrid CNN+ViT backbone added to the
Simple-CCReID codebase (`models/hybrid_backbone.py::HybridCNNViT`) on the PRCC
clothes-changing person re-identification benchmark, using the project's Clothes-based
Adversarial Loss (CAL) recipe unchanged from its ResNet50 baseline
(`configs/hybrid_cnn_vit_add_cels_cal.yaml`). The training schedule gates the clothes
classifier and the adversarial loss behind `TRAIN.START_EPOCH_CC` /
`TRAIN.START_EPOCH_ADV` (both 25, `configs/default_img.py`), which produces a sharp,
observable two-phase dynamic in the loss log: the clothes-related losses sit flat
near 5.73 for 25 epochs while the clothes classifier is literally untrained, then drop
by more than an order of magnitude the moment its optimizer switches on. Clothes-changing
(CC) retrieval on the PRCC test protocol rises from 46.6% top-1 (epoch 25, last
pre-adversarial checkpoint) to 54.9% (epoch 30, five epochs after switch-on), peaks at
55.1% top-1 / 55.1% mAP at epoch 35, and then drifts down to 52.6% by epoch 60 even as
training losses keep falling — while same-clothes (SC) retrieval is already
saturated (≥99% top-1) before the adversarial phase even begins. We also note, directly
from the config, that the pairwise (triplet) loss term carries a weight of exactly
0 in this run, so despite being logged every epoch it received no gradient. We do
not claim these findings generalize beyond this one seed, one dataset, one run.

**Keywords:** clothes-changing person re-identification, CAL, hybrid CNN+ViT backbone,
PRCC, two-phase adversarial training.

## 1. Introduction

The Simple-CCReID repository trains a backbone jointly with an identity classifier and
a clothes classifier, and periodically turns on an adversarial term (CAL) that pushes
the backbone toward clothes-invariant features (`losses/clothes_based_adversarial_loss.py`).
The codebase was extended with a second backbone option, `HybridCNNViT`
(`models/hybrid_backbone.py`), which concatenates a ResNet50 CNN branch with a
pretrained ViT-Base/16 branch before a single shared `BatchNorm1d`. The experiment
reported here trains that backbone on PRCC for 60 epochs and asks three questions,
answered only from the log actually produced:

- **RQ1.** What does the loss curve look like around the epoch where the clothes
  classifier and the adversarial term are switched on, and does the switch produce a
  visible discontinuity or a smooth transition?
- **RQ2.** Does clothes-changing retrieval improve specifically at that switch-on
  point, or does it merely track the general convergence of identity classification
  (which, per the log, is already >98% by epoch 5, long before the switch)?
- **RQ3.** Does the best checkpoint (selected by the codebase's own "best Rank-1"
  bookkeeping in `main.py`) coincide with the end of training, or does performance
  peak and then recede while losses keep decreasing?

## 2. Method

### 2.1 Backbone: concatenated CNN + ViT

`_CNNBranchPooled` (`models/hybrid_backbone.py:63-100`) is the same ResNet50 trunk and
global-pooling stage used by the plain `ResNet50` backbone
(`models/img_resnet.py`), but without its own `BatchNorm1d` — the BN is applied once,
after concatenation. With the project default `MODEL.POOLING.NAME=maxavg`
(`models/utils/pooling.py::MaxAvgPooling`, concatenating adaptive max-pool and
adaptive avg-pool), the CNN branch outputs 4096-d. `HybridCNNViT.__init__`
(`models/hybrid_backbone.py:132-161`) builds a ViT-Base/16 via `timm`
(`vit_base_patch16_224.augreg_in21k_ft_in1k`, `dynamic_img_size=True` so timm resizes
the 224×224 pretrained position embeddings to the rectangular 384×192 crop) and takes
its 768-d CLS token (`num_classes=0`). `forward` concatenates the two:

```
f = BatchNorm1d( concat( CNN_branch(x), ViT_branch(x) ) )         # (models/hybrid_backbone.py:163-169)
```

giving `FEATURE_DIM = 4096 + 768 = 4864`, matched exactly by the run's log
(`"obtained torch.Size([3873, 4864])"`, etc.). `f` is the single vector used both by
every training loss below and, unchanged, for cosine-similarity retrieval at test time
(`test.py::extract_img_feature`, L2-normalized).

### 2.2 Training losses (as configured by `configs/hybrid_cnn_vit_add_cels_cal.yaml`)

- **Identity loss** — cross-entropy with label smoothing
  (`losses/cross_entropy_loss_with_label_smooth.py`, `LOSS.CLA_LOSS=crossentropylabelsmooth`):
  $$L_{cla} = -\tfrac{1}{N}\sum_n \sum_k y'_{n,k}\log\hat p_{n,k}, \qquad y' = (1-\epsilon)\,y + \epsilon/K,\ \epsilon=0.1$$
- **Clothes classifier loss** — plain cross-entropy on a cosine-normalized classifier
  (`models/classifier.py::NormalizedClassifier`, `LOSS.CLOTHES_CLA_LOSS` default
  `cosface` in `configs/default_img.py`, but the CAL config only overrides `CLA_LOSS`
  and `CAL`, so this default stands), trained on **detached** features
  (`train.py:39`, `pred_clothes = clothes_classifier(features.detach())`) — this branch
  updates only the clothes classifier (`optimizer_cc`), never the backbone.
- **CAL adversarial loss** (`losses/clothes_based_adversarial_loss.py::ClothesBasedAdversarialLoss`,
  `LOSS.CAL=cal`, `scale=16`, `epsilon=0.1`), computed on the **same, non-detached**
  features through the same clothes classifier (`train.py:56`,
  `new_pred_clothes = clothes_classifier(features)`):
  $$L_{adv} = -\Big[(1-\epsilon)\,\mathbf 1_{c=y} + \tfrac{\epsilon}{|P|}\,\mathbf 1_{c\in P}\Big]\cdot
  \log\frac{\exp(s\,z_c)}{\exp(s\,z_c)+\sum_{c'\notin P}\exp(s\,z_{c'})}$$
  where $P$ is the set of clothes labels belonging to the same identity as the anchor
  (`pid2clothes`, built in `main.py:69-71`). Because this path is **not** detached, its
  gradient reaches the backbone through the clothes classifier's weights — the
  adversarial effect comes purely from this detach/no-detach split, with no explicit
  gradient-reversal layer.
- **Pairwise loss** — triplet with cosine distance and in-batch hard mining
  (`losses/triplet_loss.py`, `LOSS.PAIR_LOSS=triplet` default), **weighted by
  `LOSS.PAIR_LOSS_WEIGHT`, which is `0.0` by default in `configs/default_img.py` and is
  not overridden by `configs/hybrid_cnn_vit_add_cels_cal.yaml`.** The loss is computed
  and logged every epoch but multiplied by 0 before being added to the total
  (`train.py:63,65`), so in this specific run it contributed no gradient at all.
- **Total loss actually backpropagated** (`train.py:62-65`):
  $$L = \begin{cases} L_{cla} + 0\cdot L_{pair} & \text{epoch} < 25 \\ L_{cla} + L_{adv} + 0\cdot L_{pair} & \text{epoch} \ge 25 \end{cases}$$

### 2.3 Pipeline

Solid arrows are the path used at both train and test time (feature extraction);
dashed arrows are train-only branches that disappear at inference.

```mermaid
flowchart LR
    IMG["person crop\n384x192"]
    CNN["CNN branch\nResNet50 trunk + maxavg pool\n(4096-d)"]
    VIT["ViT branch\nViT-Base/16 CLS token\n(768-d)"]
    CAT["concat (4864-d)"]
    BN["shared BatchNorm1d"]
    F(("feature f\n(4864-d)"))
    RET["cosine retrieval\n(test.py)"]

    IDCLS["identity classifier\n(Linear, CE+LS)"]
    CLOCC["clothes classifier\non f.detach()"]
    CLOADV["same clothes classifier\non f (not detached)"]
    PAIR["triplet loss\n(weight = 0)"]

    IMG --> CNN --> CAT
    IMG --> VIT --> CAT
    CAT --> BN --> F
    F --> RET

    F -.-> IDCLS -.->|"L_cla"| TOTAL
    F -.->|"epoch >= 25\n(optimizer_cc)"| CLOCC -.->|"L_clothes (updates clothes clf only)"| CCUPD["clothes classifier weights"]
    F -.->|"epoch >= 25"| CLOADV -.->|"L_adv (CAL)"| TOTAL
    F -.-> PAIR -.->|"0 x L_pair"| TOTAL
    TOTAL["total loss"] -.->|"backprop"| CNN
    TOTAL -.->|"backprop"| VIT
    TOTAL -.->|"backprop"| BN

    classDef trainOnly stroke-dasharray: 4 3
    class IDCLS,CLOCC,CLOADV,PAIR,TOTAL,CCUPD trainOnly
```

### 2.4 Algorithm walkthrough (`train_cal`, `train.py:10-104`)

For each batch: (1) forward the backbone once to get `features`; (2) forward the
identity classifier and the **detached**-feature clothes classifier; (3) if
`epoch >= START_EPOCH_CC`, step the clothes classifier's own optimizer on
`clothes_loss` alone (lines 44-52) — this is the branch that actually teaches the
clothes classifier to recognize clothes; (4) forward the **same** clothes classifier a
second time on the **non-detached** `features` to get `new_pred_clothes`, and compute
`adv_loss` from it (line 56-59); (5) if `epoch >= START_EPOCH_ADV`, add `adv_loss` to
the backbone's total loss (line 62-65) and step the main optimizer. The decisive
lines are 44 and 62: both are gated by the *same* epoch threshold (25 in this config),
so the clothes classifier and the adversarial signal turn on together — which is
exactly the discontinuity Section 3 measures.

## 3. Experimental Setup

- **Data.** PRCC (`data/datasets/prcc.py`), evaluated with the codebase's dedicated
  `test_prcc` protocol (`test.py:153-202`): a *same-clothes* query set and a
  *clothes-changing* query set are each matched against one gallery. The log reports
  extracted feature matrices of shape `(3873, 4864)` for the same-clothes query set,
  `(3543, 4864)` for the clothes-changing query set, and `(3384, 4864)` for the
  gallery — the exact sizes printed at every evaluation.
- **Model.** `MODEL.NAME=hybrid_cnn_vit`, `FEATURE_DIM=4864`, input `384x192`
  (`configs/hybrid_cnn_vit_add_cels_cal.yaml`). Logged model size: **109.31642M**
  parameters (`"Model size: {:.5f}M"`, `models/__init__.py::build_model`).
- **Optimizer / schedule.** Not overridden by the hybrid config, so it inherits
  `configs/default_img.py`: Adam, `LR=3.5e-4`, `WEIGHT_DECAY=5e-4`, `BACKBONE_LR=0`
  (single optimizer group — no separate LR for the pretrained CNN/ViT weights),
  step decay at epochs `[20, 40]` (`gamma=0.1`), `MAX_EPOCH=60`,
  `START_EPOCH_CC=START_EPOCH_ADV=25`. Batch size 64 (`DATA.TRAIN_BATCH`,
  `hybrid_cnn_vit_add_cels_cal.yaml`), confirmed by the log's `271/271` iterations per
  epoch. `TRAIN.AMP=True`.
- **Evaluation cadence.** Every 5 epochs (`TEST.EVAL_STEP=5` default), plus a final
  evaluation at epoch 60.
- **Hardware / environment.** Single process, single GPU (`WORLD_SIZE=1` per
  `main.py`'s defaults; DDP is skipped when world size is 1). Path prefixes in the
  log (`/content/Simple-CCReID/...`) indicate a Colab session; the exact GPU model is
  **not printed anywhere in the provided log**, so it is left unspecified rather than
  guessed. Total wall-clock **1:45:11**, of which pure training time was **0:54:19**
  across 60 epochs (≈53-54s/epoch, consistent with the per-epoch `Time:` field logged
  throughout).
- **Runs.** One run, one seed. No repeated-seed statistics were collected in this
  experiment (unlike a design that would report mean±std over several seeds) — any
  reader should treat the numbers below as a single sample, not a distribution.

## 4. Results and Discussion

### 4.1 The clothes-related losses are exactly flat until the switch epoch, then collapse an order of magnitude in one step

For epochs 1-25, `CloLoss` and `AdvLoss` sit in a narrow band around 5.73-5.75
(min 5.7271 at epoch 2, max 5.7502 at epoch 19) — consistent with the clothes
classifier being randomly initialized and never updated in this phase, since
`optimizer_cc.step()` is only reached once `epoch >= START_EPOCH_CC` (`train.py:44`).
At epoch 26 (the first epoch with 0-indexed `epoch=25`), `CloLoss` drops from 5.7484
(epoch 25) to 1.9318, and `AdvLoss` from 5.7443 to 1.9619, in a **single epoch**. One
epoch later (epoch 27) both are already below 0.29, and by epoch 30 both are below
0.11. `CloAcc` (the clothes classifier's own train accuracy) jumps from 0.24%
(epoch 25) to 86.25% (epoch 26) to 99.72% (epoch 27). Fig. 1 shows this as a near-vertical
transition (see `paper/figures/fig1_loss_curves.png`). This directly answers **RQ1**:
the transition is a sharp discontinuity, not a smooth ramp, because both gating
conditions in `train.py` share the same threshold and both losses are functions of the
same (until-then-frozen) clothes classifier.

### 4.2 Clothes-changing retrieval jumps specifically at the switch epoch, while identity accuracy had already saturated 20 epochs earlier

Train identity accuracy (`Acc`) is already 98.24% by epoch 5 and 99.9%+ from epoch 21
onward — it is not still rising when the adversarial phase begins at epoch 26. Yet
clothes-changing top-1 on the test set moves from 46.6% (epoch 25, the last
pre-adversarial checkpoint) to 54.9% (epoch 30) — a **+8.3-point** jump measured across
exactly the five epochs that straddle the switch-on — and mAP moves from 45.8% to
55.6% over the same interval (Table in `paper/scripts/log_data.py::TEST_EVAL`). Because
identity discrimination was already essentially solved before the switch, this jump
cannot be attributed to "the model is still generally converging"; it lines up with
the epoch at which the adversarial term starts contributing gradient at all. This is
the answer to **RQ2** available from this one log: the CC gain co-occurs with, and
only with, the CAL activation window, not with continued identity-loss descent (which
was already flat by then; `ClaLoss` only fell from 0.879 to 0.865 over epochs 25-60,
a much smaller relative change than the CC-metric jump).

### 4.3 Same-clothes retrieval was already saturated before the adversarial phase, and stays flat regardless

Same-clothes top-1 is 99.0% at epoch 5 and never drops below 99.5% at any later
checkpoint (Fig. 2). It shows no analogous jump at epoch 26. This is expected given
what CAL is designed to change: it targets clothes-*invariance*, which by construction
should matter for the clothes-changing query set and not for the same-clothes one,
where the correct gallery match already wears the query's own clothes. The same-clothes
curve serves here as an internal check that the CC-specific jump in §4.2 is not simply
a generic quality improvement showing up everywhere in the same epoch window.

### 4.4 The best checkpoint (epoch 35) is not the last one, and clothes-changing performance recedes afterward even as training losses keep falling

`main.py`'s own best-Rank-1 bookkeeping recorded its maximum at **epoch 35**
(top-1 55.1%, which the log's `test_prcc` reports as the *clothes-changing* result,
since `test_prcc` returns the clothes-changing `cmc[0]`, `test.py:196-201`). From
epoch 35 to epoch 60, CC top-1 recedes from 55.1% to 52.6% (mAP from 55.1% to 54.0%),
non-monotonically but with a clear downward drift, while every training loss
(`ClaLoss`, `CloLoss`, `AdvLoss`) is still falling or flat-near-zero over the same
window and train `Acc`/`CloAcc` are both pinned near 100%. This answers **RQ3**: the
run does *not* peak at the final epoch; the checkpoint-selection logic in `main.py`
(saving whenever `rank1 > best_rank1`) was necessary here, since simply taking the
epoch-60 weights would have under-performed the true best by 2.5 CC top-1 points. We
read this as consistent with mild overfitting to the training identities/clothes once
both objectives are close to saturated on the training set, but we did not run a
second seed or a longer/shorter schedule to test that interpretation further, so it
remains a plausible reading rather than a demonstrated cause.

### 4.5 The pairwise loss term contributed no gradient in this run

`LOSS.PAIR_LOSS_WEIGHT` is `0.0` in `configs/default_img.py` and is not touched by
`configs/hybrid_cnn_vit_add_cels_cal.yaml`. `PairLoss` is nonetheless logged every
epoch (it falls from 0.533 at epoch 1 to 0.002 by epoch 60), which could easily be
misread as evidence that triplet loss is helping shape the embedding. Per
`train.py:63,65`, it is multiplied by `config.LOSS.PAIR_LOSS_WEIGHT` before being
added to the optimized loss, so at weight `0.0` its gradient contribution is exactly
zero regardless of its value; the observed decline is a side effect of the feature
space becoming more separated under `L_cla + L_adv` alone, not evidence that the
triplet term is doing anything in this configuration. Anyone reusing this log to
argue "triplet loss helped" would be mis-citing it.

### 4.6 Caveats

This is a single run on a single dataset (PRCC) with a single seed; there is no
repeated-seed table analogous to a multi-seed robustness study, so the exact
epoch-30 jump size (+8.3 CC top-1 points) should be read as one observed instance, not
a guaranteed effect size. Evaluation only happens every 5 epochs
(`TEST.EVAL_STEP=5`), so the true peak could lie at an unmeasured epoch between 30 and
40. The exact GPU model and PRCC's own train-set identity/clothes counts are not
printed anywhere in the provided log and are therefore not reported here rather than
guessed. Finally, the run used the ResNet50-baseline optimizer recipe unchanged
(`BACKBONE_LR=0`, single LR for both pretrained CNN and pretrained ViT weights and
freshly-initialized layers alike) — whether a split learning rate would change the
epoch-26 dynamic is not something this log can answer.

### 4.7 A separately reproduced ResNet50 baseline lands well below both the literature number and this run

Since this report was first written, we separately reproduced the plain ResNet50 CAL
baseline directly from Gu et al.'s public codebase (its first commit), on our own
hardware, in a session separate from the Colab session that produced the run described
above — after patching a device-placement bug (`pid2clothes[pids]` indexed with a
tensor on the wrong device) and a mixed-precision dtype bug (`clothes_classifier`
receiving a half-precision feature tensor) in `train.py` that block the original code
from running under current tooling. That run reached **46.4% CC top-1 / 46.6% mAP**
after 60 epochs — well below both Gu et al.'s own published ResNet50 CAL numbers
(55.2%/55.8%) and this run's own 55.1%/55.1% (§4.4). This is a reproducibility gap we
cannot explain from either log alone, and we did not tune anything to close it. The
full literature-vs-reproduced-vs-hybrid comparison, including a four-way bar chart, is
maintained in `paper/main.tex` (the submission draft) rather than duplicated here,
since this report stays scoped to the single hybrid-backbone training log it was
written from.

## 5. Conclusion

One full 60-epoch run of the hybrid CNN+ViT backbone on PRCC shows a training-dynamics
story that is fully visible in the raw log: the clothes classifier and the CAL
adversarial term are both gated behind the same epoch threshold
(`START_EPOCH_CC=START_EPOCH_ADV=25`), producing a one-epoch collapse in the clothes-related
losses and, five epochs later, an 8.3-point jump in clothes-changing top-1 that has no
counterpart in the already-saturated same-clothes metric — evidence that the gain
tracks the adversarial switch-on specifically, not generic convergence. The run's best
checkpoint (epoch 35, CC top-1/mAP 55.1%) precedes the final epoch by 25 epochs, after
which CC performance drifts down by ~2.5 points despite training losses continuing to
fall, and the pairwise loss term is confirmed, from the config, to have contributed no
gradient throughout. These are observations from one run and are reported as such.

## Reference

Gu, X., Chang, H., Ma, B., Bai, S., Shan, S., Chen, X.: Clothes-Changing Person
Re-identification with RGB Modality Only. CVPR (2022). (CAL loss and the PRCC-CC
evaluation protocol reused unchanged by this codebase, per `README.md`.)
