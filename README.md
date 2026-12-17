# ViT Relevance Maps

[![tests](https://github.com/SooryaSankar05/vit-relevance-maps/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/vit-relevance-maps/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SooryaSankar05/vit-relevance-maps/blob/main/demo.ipynb)

**Which pixels made a Vision Transformer choose its class?** This repository implements three explanation methods
for a pretrained ViT from scratch in PyTorch, overlays the result on the input image, and checks with five
quantitative tests that the maps are *correct*, not just plausible-looking.

No interpretability library (Grad-CAM, Captum, etc.) is used. `timm` is used only to download the pretrained model.

| "Siamese cat" (the model's top class) | Same image, asked to explain "dingo" |
|---|---|
| ![](outputs/catdog_vit_base_patch16_224_t284.png) | ![](outputs/catdog_vit_base_patch16_224_t273.png) |

## Key results

Measured on ViT-B/16 (500 ImageNet-subset images) and confirmed on DeiT-S/16:

| Question | Answer |
|---|---|
| Which method best captures what drives the decision? | **Gradient-weighted rollout**: deletion AUC 0.33, against 0.59 for a random map |
| Which method localises the object best? | **ViT Grad-CAM**: 94 % of relevance lands on the correct object (chance is 25 %) |
| Is plain attention rollout a valid explanation? | **No.** It is identical for every class and survives randomising the classifier (ρ = 1.00) |
| Anything ViT-specific to watch for? | **Yes.** Background "artifact tokens" in every image attract relevance but do not affect the prediction |

## How to run

**No install:** open [`demo.ipynb` in Colab](https://colab.research.google.com/github/SooryaSankar05/vit-relevance-maps/blob/main/demo.ipynb)
and use *Run all*. It explains sample images, switches the target class, and lets you upload your own photo.

**Locally.** Tested with **Python 3.12.10** on Windows 11, on an RTX 3050 Laptop GPU and on CPU only (i7-12700H).
Linux and macOS were not tested. From the repository folder:

```bash
# Windows (PowerShell; if it refuses to run Activate.ps1: Set-ExecutionPolicy -Scope Process Bypass)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate

# NVIDIA GPU (CUDA 12.4 build; for another CUDA version see pytorch.org)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# or CPU only, Windows or Linux (macOS: skip this line)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
# then, in every case
pip install -r requirements.txt
```

Run:

```bash
pytest -q tests                                           # 11 tests, ~15 s, random weights, no download needed

python explain.py --image images/catdog.jpg               # explain the predicted class
python explain.py --image images/catdog.jpg --target 273  # explain any ImageNet class (273 = dingo)
python explain.py --image "images/*.jpg" --model deit_small_patch16_224   # any CLS-token timm ViT
```

Each run writes `outputs/<image>_<model>_t<class>.png`: the input, then one overlay per method. The first run
downloads the model weights (about 330 MB); after that a run takes about 10 s per image on CPU.

To reproduce the validation numbers (Imagenette, a 10-class ImageNet subset, about 340 MB):

```bash
mkdir data
curl -L -o data/imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz   # Windows PowerShell: curl.exe
tar -xzf data/imagenette2-320.tgz -C data
python validate.py --n 500                                # ~13 min on an RTX 3050 Laptop GPU, ~2 h on CPU
python validate.py --model deit_small_patch16_224 --n 200
```

Results go to `outputs/<model>/results.json`, with the figures shown below.

## Approach

**Model:** `vit_base_patch16_224` (ImageNet-1k). A 224×224 image becomes a 14×14 grid of 16-pixel patches plus
one CLS token. The model has 12 transformer blocks with 12 attention heads each. The classifier reads only the
CLS token, so the question "which regions mattered?" becomes "how much information flowed from each patch
token into the CLS token?".

| Method (CLI name) | Idea | Class-specific? |
|---|---|---|
| Attention rollout (`rollout`), Abnar & Zuidema 2020 | Multiply the head-averaged attention matrices through all blocks, adding the identity for the skip connection | No (baseline) |
| ViT Grad-CAM (`gradcam`), adapted from Selvaraju et al. 2017 | Grad-CAM applied to the patch tokens entering the last block | Yes |
| **Gradient-weighted rollout** (`chefer`, default), Chefer et al. 2021 | Rollout in which each attention map is first weighted by its gradient for the target class: `R ← R + mean_h[(∇A ⊙ A)⁺] · R` | Yes |

### Adapting the methods to a Vision Transformer

- **There is no feature map.** CNN Grad-CAM needs a spatial `C×H×W` activation. In a ViT the spatial axis is the
  token axis, so the 196 patch tokens act as pixels and the 768 embedding dimensions act as channels. Channels
  are weighted by their mean gradient, passed through ReLU, and reshaped to 14×14.
- **Choice of layer.** Grad-CAM reads the input of the last block's attention (`blocks[-1].norm1`). After that
  block only the CLS token reaches the classifier, so later patch tokens receive no gradient.
- **Getting the attention matrices out.** timm uses a fused attention kernel that never stores the attention
  matrix. Each block is switched to its explicit implementation (`fused_attn = False`), and a hook on
  `attn_drop` captures the post-softmax attention exactly as used in `A @ V`. A test confirms the logits do not
  change.
- **Skip connections.** Attention is only part of each block; the skip connection carries the token itself.
  Rollout models this with `+I`, and gradient-weighted rollout with `R + Ā·R`.
- **Multiple heads.** Heads are averaged *after* gradient weighting and after clamping negatives. A head counts
  only if it moved information that increased the target score.
- **Back to pixels.** The CLS row is reshaped to 14×14, upsampled bilinearly to 224×224, and overlaid on the
  exact centre crop the model saw.
- **Other ViTs.** The number of prefix tokens is read from `model.num_prefix_tokens` and skipped.

### Decisions and assumptions

- **Explain the logit, not the softmax probability.** The gradient of a softmax probability mixes in every other
  class.
- **Measure at patch level.** The model sees 16×16 patches, so the deletion and insertion tests remove whole
  patches. Removing single pixels would test the upsampling, not the method.
- **Perturbation baselines.** Deleted patches are set to the dataset-mean colour. Insertion starts from a heavily
  blurred copy of the image.
- **Supported models.** timm ViTs whose classifier reads the CLS token alone (`global_pool="token"`), such as ViT
  and DeiT. `explain.py` refuses models that average the patch tokens (e.g. BEiT) or add a distillation head
  (distilled DeiT), because the CLS row would not explain their prediction.

## Validation

A heatmap that looks plausible proves little: Adebayo et al. (2018) showed that an edge detector passes that test.
Every claim below is therefore a measurement.

### 1. The instrumentation is exact (`tests/test_correctness.py`)

Eleven tests run on randomly initialised models, so no download is needed:
- **Hooks are harmless:** the hooked model gives the same logits as the stock fused model (tolerance 1e-5).
- **Attention is captured correctly:** each captured attention matrix is a valid softmax (rows sum to 1,
  non-negative), with one per block and the correct shape.
- **Gradients are right:** a finite-difference check perturbs the attention matrix itself and compares
  `(f(A+εD) − f(A−εD)) / 2ε` with the autograd gradient, in float64 (relative tolerance 1e-4).
- **Class behaviour:** class-specific methods change with the target class; rollout provably does not.
- **Analytic case:** with uniform attention, rollout spreads relevance evenly.
- **Unsupported models are refused:** BEiT and distilled DeiT do not classify from the CLS token alone, so
  `ViTExplainer` raises an error instead of explaining the wrong thing; a missing image is a one-line CLI error.

### 2. Faithfulness: do the highlighted patches drive the prediction? (500 images)

The patches are ranked by the map. **Deletion** greys out the top-ranked patches, 14 at a time; a faithful map
makes the class probability drop fast (lower AUC is better). **Insertion** restores them onto a blurred image; a
faithful map makes it rise fast (higher AUC is better). Values are mean ± standard error.

| Method | Deletion AUC ↓ | Insertion AUC ↑ |
|---|---|---|
| Random map (baseline) | 0.590 ± 0.009 | 0.429 ± 0.009 |
| Attention rollout | 0.506 ± 0.010 | 0.431 ± 0.009 |
| ViT Grad-CAM | 0.352 ± 0.010 | 0.479 ± 0.008 |
| **Gradient-weighted rollout** | **0.332 ± 0.009** | **0.501 ± 0.008** |

![deletion and insertion curves](outputs/vit_base_patch16_224/deletion_insertion.png)

Gradient-weighted rollout is the most faithful on both tests. Plain rollout is no better than random on
insertion: it shows where the model looks, not what drives the class.

### 3. Localisation: is the relevance on the right object?

Four images of different classes are tiled into a 2×2 mosaic. Each quadrant's class is explained, and the test
measures the share of relevance inside the correct quadrant. The right answer is known by construction, so no
human labelling is needed. Chance is 25 %.

| Method | Relevance in the correct quadrant |
|---|---|
| Attention rollout | 0.250 ± 0.003 (exactly chance) |
| **ViT Grad-CAM** | **0.940 ± 0.005** |
| Gradient-weighted rollout | 0.521 ± 0.004 |

![pointing game example](outputs/vit_base_patch16_224/pointing_game_example.png)

Rollout scores exactly chance because it gives the same map whatever class is asked. Grad-CAM localises best.
Gradient-weighted rollout is well above chance but leaks some relevance into other quadrants, partly through
the artifact tokens in section 5.

**The two winners answer different questions.** Gradient-weighted rollout best identifies the patches that drive
the decision; Grad-CAM draws the tightest outline around the object. Gradient-weighted rollout is the default,
because explaining the decision is the goal.

### 4. Sanity check: does the map depend on the model's weights? (Adebayo et al. 2018)

The classifier head is randomised, then the blocks from the top down. The test compares the new map with the
original using Spearman ρ, over 20 images. A map that does not change when the weights it claims to explain are
destroyed is not explaining the model.

| Randomised | Rollout | ViT Grad-CAM | Gradient-weighted rollout |
|---|---|---|---|
| Head only | **1.00** | −0.11 | 0.77 |
| + block 11 | 0.99 | −0.23 | 0.74 |
| + blocks 9–11 | 0.98 | 0.09 | 0.60 |
| + blocks 6–11 | 0.95 | −0.14 | 0.32 |
| All blocks | 0.21 | −0.04 | −0.06 |

- **Rollout fails.** Randomising the classifier and half the network leaves it unchanged (ρ ≥ 0.95), because it
  never looks at the output.
- **Gradient-weighted rollout passes.** It degrades steadily as more weights are destroyed.
- **Grad-CAM is the most head-sensitive.** It changes as soon as the head changes, consistent with reading only
  the last layer.

### 5. A ViT-specific finding: background artifact tokens

From about block 4 onward, a few background patches in ViT-B/16 develop tokens with **more than 3× the median
norm**. These are the "register" tokens described by Darcet et al. (2023), *Vision Transformers Need Registers*.
At block 8 they appear in **200 of 200** images and make up 1.9 % of the patches.

![artifact tokens](outputs/vit_base_patch16_224/artifacts.png)

| | Rollout | ViT Grad-CAM | Gradient-weighted rollout |
|---|---|---|---|
| Share of relevance on artifact patches (1.9 % of patches) | 5.7 % | 0.0 % | 9.4 % |

**They do not affect the decision.** Deleting only the artifact patches changes the class probability by
−0.0001, against −0.0021 for the same number of random patches. Other tokens use them as scratch space, so
attention flows through them, but the class evidence is elsewhere.

**I expected gradient weighting to remove them. It does not.** It puts *more* relevance on them than plain rollout
(9.4 % vs 5.7 %), because the gradient flows through the same attention edges. Grad-CAM, which reads the patch
tokens directly, ignores them.

*Practical rule:* an isolated hot spot on plain background in a rollout-style map is most likely an artifact
token, not evidence. The structural fix is a model trained with registers. `explain.py` already skips extra prefix
tokens, but a register model has not been validated here.

### 6. Do the conclusions hold on a second model? DeiT-S/16 (200 images)

| | Rollout | ViT Grad-CAM | Gradient-weighted rollout | Random |
|---|---|---|---|---|
| Deletion AUC ↓ | 0.375 | 0.245 | **0.225** | 0.487 |
| Insertion AUC ↑ | 0.434 | 0.510 | **0.542** | 0.413 |
| Pointing game (chance 0.25) | 0.250 | **0.815** | 0.494 | – |
| Spearman ρ after randomising the head | 1.00 (fails) | 0.10 | 0.74 | – |
| Relevance on artifact tokens | 2.1 % | 0.3 % | 2.4 % | – |

The ranking of the methods is the same on both models. DeiT-S also has artifact tokens (196 of 200 images), but
they are rarer (1.1 % of patches) and attract less relevance. The artifact problem depends on the model, not on
the explanation method.

## Limitations

- **Not a segmentation.** The maps have patch resolution (16 px), so fine object boundaries are not meaningful.
- **Faithfulness has no ground truth.** Deletion and insertion are standard proxies; they depend on the choice of
  baseline (mean colour, blur).
- **Wrong predictions are explained as wrong.** The swimming golden retriever (`images/retriever_swim.jpg`) is
  classified as an otter ([map](outputs/retriever_swim_vit_base_patch16_224_t360.png)), and the map explains *otter*.
  That is the intended behaviour.

## Project structure

```
explain.py               ViTExplainer (the three methods), overlay helpers and the CLI
demo.ipynb               Colab demo: sample images, class switching, upload your own
validate.py              tests 2–6 above; writes outputs/<model>/results.json and figures
tests/test_correctness.py  test 1: instrumentation checks, unsupported models, CLI errors
images/                  showcase images; sources and licences in images/SOURCES.md
outputs/                 showcase figures and validation results for ViT-B/16 and DeiT-S/16
requirements.txt         pinned versions (tested with Python 3.12.10)
.github/workflows/       runs the tests on every push (CPU, Ubuntu)
```

## References

- Abnar & Zuidema (2020). *Quantifying Attention Flow in Transformers.*
- Chefer, Gur & Wolf (2021). *Generic Attention-model Explainability for Interpreting Bi-Modal and
  Encoder-Decoder Transformers.*
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.*
- Adebayo et al. (2018). *Sanity Checks for Saliency Maps.*
- Darcet et al. (2023). *Vision Transformers Need Registers.*

Showcase images are from Wikimedia Commons under CC licences (see `images/SOURCES.md`). Validation uses
[Imagenette](https://github.com/fastai/imagenette), a subset of ImageNet.
