# ViT Relevance Maps

[![tests](https://github.com/SooryaSankar05/vit-relevance-maps/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/vit-relevance-maps/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SooryaSankar05/vit-relevance-maps/blob/main/demo.ipynb)

**Which pixels made a Vision Transformer choose its class?** This project answers that with three explanation
methods, written from scratch in PyTorch, drawn as heatmaps over the image. Red means "this part mattered".

No interpretability library (Grad-CAM, Captum, etc.) is used; `timm` only downloads the pretrained model.

![Explaining "Siamese cat", then "dingo", for the same image](docs/class_switch.gif)

*The same image explained twice: first for the model's answer, "Siamese cat", then for "dingo". The two
class-aware maps (gradcam, chefer) jump from the cat to the dog; plain attention rollout cannot change.*

## The three methods

| Method | Idea in one line | Follows the class you ask about? |
|---|---|---|
| Attention rollout (`rollout`) | Multiply the attention maps of all 12 layers together | No |
| ViT Grad-CAM (`gradcam`) | Weight the last layer's patch features by their gradient | Yes |
| **Gradient-weighted rollout** (`chefer`, default) | Rollout, but each attention map is first weighted by its gradient | Yes |

## Results

Measured on ViT-B/16 (500 images) and confirmed on a second model, DeiT-S/16:

| Question | Answer |
|---|---|
| Which method best finds what drives the decision? | **Gradient-weighted rollout**: hiding its top patches drops the score fastest (deletion AUC 0.33; a random map gets 0.59) |
| Which method outlines the object best? | **ViT Grad-CAM**: 94 % of the heat lands on the right object (chance is 25 %) |
| Is plain attention rollout a real explanation? | **No.** It is the same for every class and does not change when the classifier is scrambled |
| Anything to watch for? | **Yes.** Stray hot spots on plain background are "artifact tokens" of the model, not evidence |

Correctness is tested, not assumed: the hooks do not change the model's output, and the gradients pass a
finite-difference check. How each test works, with all numbers and figures: [`docs/DETAILS.md`](docs/DETAILS.md).

## How to run

**No install:** open [`demo.ipynb` in Colab](https://colab.research.google.com/github/SooryaSankar05/vit-relevance-maps/blob/main/demo.ipynb)
and click *Runtime → Run all*. It explains sample images, switches the class, and lets you upload your own photo.

**On your computer** (tested with Python 3.12.10 on Windows 11, GPU and CPU only; Linux and macOS not tested):

```bash
# Install (Windows PowerShell; on Linux/macOS use python3.12 -m venv .venv and source .venv/bin/activate)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # no NVIDIA GPU: cu124 -> cpu
pip install -r requirements.txt

# Explain an image (writes outputs/<image>_<model>_t<class>.png)
python explain.py --image images/catdog.jpg               # the class the model picked
python explain.py --image images/catdog.jpg --target 273  # any ImageNet class (273 = dingo)
python explain.py --image "images/*.jpg" --model deit_small_patch16_224   # all images, another ViT

# Tests (11 tests, ~15 s, no download needed)
pytest -q tests
```

The first run downloads the model (about 330 MB); after that an image takes about 10 s on CPU. To reproduce the
validation numbers, see [`docs/DETAILS.md`](docs/DETAILS.md#validation) and the commands below.

```bash
mkdir data
curl -L -o data/imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz   # Windows: curl.exe
tar -xzf data/imagenette2-320.tgz -C data
python validate.py --n 500                                # ~13 min on an RTX 3050 Laptop GPU, ~2 h on CPU
python validate.py --model deit_small_patch16_224 --n 200
```

## Limitations

- **Coarse maps:** the model sees 16×16-pixel patches, so the maps cannot show fine edges.
- **No ground truth for "faithful":** the deletion and insertion tests are standard proxies, not proof.
- **Wrong answers are explained as wrong:** a swimming golden retriever is classified as an otter, and the
  [map](outputs/retriever_swim_vit_base_patch16_224_t360.png) explains *otter*. That is the intended behaviour.
- **Supported models:** ViTs that classify from the CLS token alone (ViT, DeiT). BEiT and distilled DeiT are refused.

## Files

```
explain.py          the three methods and the command-line tool
demo.ipynb          Colab demo
validate.py         validation tests 2–6 (docs/DETAILS.md); writes outputs/<model>/results.json and figures
tests/              correctness tests (test 1)
images/, outputs/   sample images (sources in images/SOURCES.md) and result figures
docs/DETAILS.md     method details, all validation results, references
```
