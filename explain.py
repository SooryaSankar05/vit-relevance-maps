"""Class-relevance maps for Vision Transformers, written from scratch (no interpretability libraries).

Methods
  rollout  - Attention rollout (Abnar & Zuidema, 2020). Class-agnostic baseline.
  gradcam  - Grad-CAM (Selvaraju et al., 2017) adapted to ViT tokens.
  chefer   - Gradient-weighted attention rollout (Chefer et al., 2021, "Generic Attention-model
             Explainability"). Class-specific; the main method.

Usage
  python explain.py --image images/catdog.jpg               # predicted class
  python explain.py --image images/catdog.jpg --target 281  # explain "tabby cat"
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

METHODS = ("rollout", "gradcam", "chefer")


class ViTExplainer:
    """Wraps a timm ViT and records what every method needs in a single forward pass:
    the softmax attention of every block and the token features entering the last block's attention."""

    def __init__(self, model: torch.nn.Module):
        # every method reads the CLS row, so the classifier must use the CLS token alone
        pool = getattr(model, "global_pool", None)
        if pool != "token" or hasattr(model, "head_dist"):
            raise ValueError(f"{type(model).__name__} (global_pool={pool!r}"
                             f"{', distillation head' if hasattr(model, 'head_dist') else ''}) is not supported: "
                             "only ViTs that classify from the CLS token alone (global_pool='token', no head_dist)")
        self.model = model.eval()
        self.n_prefix = model.num_prefix_tokens          # CLS (+ distillation / register tokens)
        self.grid = model.patch_embed.grid_size           # (14, 14) for 224px / patch 16
        self._attn, self._feats = [], None
        for blk in model.blocks:
            # The fused SDPA kernel never materialises the attention matrix; the explicit path does
            # (mathematically identical - checked in tests/test_correctness.py).
            blk.attn.fused_attn = False
            # attn_drop is applied right after softmax, so its output is exactly the attention matrix A.
            blk.attn.attn_drop.register_forward_hook(lambda m, i, o: self._attn.append(o))
        model.blocks[-1].norm1.register_forward_hook(lambda m, i, o: setattr(self, "_feats", o))

    def forward(self, x):
        self._attn = []
        return self.model(x)

    @torch.no_grad()
    def predict(self, x):
        return self.forward(x)   # forward() clears the hook buffer; calling model() directly leaked every attention map

    def explain(self, x, method="chefer", target=None):
        """x: (1,3,H,W) preprocessed. Returns (map over the patch grid as np.ndarray in [0,1], target, logits)."""
        assert method in METHODS and x.shape[0] == 1
        logits = self.forward(x)
        target = int(logits.argmax()) if target is None else int(target)
        attn, feats = self._attn, self._feats          # attn: depth x (1, heads, N, N)
        p = self.n_prefix

        if method == "rollout":
            rel = self._rollout([a.detach() for a in attn])
            cam = rel[0, p:]                            # CLS row -> patch tokens
        else:
            grads = torch.autograd.grad(logits[0, target], attn + [feats])
            if method == "chefer":
                rel = self._chefer([a.detach() for a in attn], grads[:-1])
                cam = rel[0, p:]
            else:  # gradcam on tokens: channels = embedding dims, spatial = patch tokens
                f, g = feats.detach()[0, p:], grads[-1][0, p:]      # (n_patches, C)
                weights = g.mean(0)                                  # global-average-pool the gradients
                cam = F.relu(f @ weights)
        cam = cam.reshape(self.grid).float()
        cam = cam - cam.min()
        cam = cam / cam.max().clamp_min(1e-12)
        return cam.cpu().numpy(), target, logits.detach()

    @staticmethod
    def _rollout(attn):
        n = attn[0].shape[-1]
        eye = torch.eye(n, device=attn[0].device)
        rel = eye
        for a in attn:
            a = 0.5 * a[0].mean(0) + 0.5 * eye          # identity term models the residual connection
            a = a / a.sum(-1, keepdim=True)
            rel = a @ rel
        return rel

    @staticmethod
    def _chefer(attn, grads):
        n = attn[0].shape[-1]
        rel = torch.eye(n, device=attn[0].device)
        for a, g in zip(attn, grads):
            a_bar = (g[0] * a[0]).clamp(min=0).mean(0)  # keep heads' positive class evidence, avg heads
            rel = rel + a_bar @ rel                      # residual-aware accumulation
        return rel


def load(model_name="vit_base_patch16_224", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=True).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**cfg)
    return ViTExplainer(model), transform, device


def class_name(idx):
    return timm.data.ImageNetInfo().index_to_description(idx)


def upsample(cam, size):
    """Patch-grid map -> pixel map (bilinear), so each 16x16 patch's relevance spreads smoothly."""
    t = torch.from_numpy(cam)[None, None]
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()


def overlay(img: np.ndarray, cam: np.ndarray, alpha=0.5):
    heat = plt.get_cmap("jet")(upsample(cam, img.shape[:2]))[..., :3]
    return (1 - alpha) * img + alpha * heat


def denorm(transform, x):
    """Preprocessed (3,H,W) tensor -> float RGB image in [0,1] (what the model actually sees)."""
    norm = transform.transforms[-1]
    mean, std = torch.as_tensor(norm.mean)[:, None, None], torch.as_tensor(norm.std)[:, None, None]
    return (x.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def to_display(transform, pil):
    return denorm(transform, transform(pil))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, nargs="+")
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--target", type=int, default=None, help="ImageNet class index (default: top-1)")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    # Windows shells do not expand wildcards, so expand them here (a plain path is kept as is)
    paths = [p for pattern in args.image for p in (sorted(glob.glob(pattern)) or [pattern])]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        ap.error(f"image not found: {' '.join(missing)}")

    ex, transform, device = load(args.model)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for path in paths:
        pil = Image.open(path).convert("RGB")
        x = transform(pil)[None].to(device)
        img = to_display(transform, pil)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
        axes[0].imshow(img)
        for ax, m in zip(axes[1:], METHODS):
            cam, tgt, logits = ex.explain(x, m, args.target)
            ax.imshow(overlay(img, cam))
            ax.set_title(m)
        prob = logits.softmax(-1)[0, tgt].item()
        axes[0].set_title(f"{class_name(tgt)} (p={prob:.2f})")
        for ax in axes:
            ax.axis("off")
        out = Path(args.out) / f"{Path(path).stem}_{args.model}_t{tgt}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"{path}: class {tgt} '{class_name(tgt)}' p={prob:.3f} -> {out}")


if __name__ == "__main__":
    main()
