"""Quantitative validation of the three explanation methods on Imagenette (ImageNet subset).

  1. Faithfulness  - deletion / insertion AUC (Petsiuk et al., 2018) at patch granularity, vs a random map.
  2. Localisation  - grid pointing game (Bohle et al., 2021): 2x2 mosaics of 4 classes, share of positive
                     relevance that lands in the quadrant of the explained class. Chance = 25%.
  3. Sanity        - cascading weight randomisation (Adebayo et al., 2018): a faithful map must decorrelate
                     from the original when the weights it supposedly explains are destroyed.
  4. Artifacts     - share of relevance that lands on high-norm "artifact" tokens (Darcet et al., 2023).

  python validate.py --data data/imagenette2-320/val --n 500
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from torchvision.transforms.functional import gaussian_blur

from explain import METHODS, ViTExplainer, denorm, load, overlay

# Imagenette folder (WordNet id) -> ImageNet-1k class index
WNID_TO_IDX = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
               "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
STEPS = 14  # 196 patches removed / inserted 14 at a time


def sample_images(root, n, seed=0):
    items = [(p, WNID_TO_IDX[d.name]) for d in sorted(Path(root).iterdir()) for p in sorted(d.glob("*"))]
    random.Random(seed).shuffle(items)
    return items[:n]


def random_map(grid, rng):
    return rng.random(grid)


def patch_order(cam):
    return np.argsort(-cam.ravel(), kind="stable")


def perturbation_batch(x, start, end, order, patch):
    """STEPS+1 images: start, then the top-ranked patches progressively copied from `end`."""
    g = x.shape[-1] // patch
    mask = torch.zeros(STEPS + 1, 1, g, g, device=x.device)
    per = len(order) // STEPS
    for s in range(1, STEPS + 1):
        idx = torch.as_tensor(order[: s * per], device=x.device)
        mask[s].view(-1)[idx] = 1
    mask = F.interpolate(mask, scale_factor=patch, mode="nearest")
    return start * (1 - mask) + end * mask


@torch.no_grad()
def curve(ex, batch, target):
    return ex.predict(batch).softmax(-1)[:, target].cpu().numpy()


def auc(y):
    return float(np.trapezoid(y, dx=1 / (len(y) - 1)))


def faithfulness(ex, transform, device, items, rng):
    patch = ex.model.patch_embed.patch_size[0]
    names = list(METHODS) + ["random"]
    res = {m: {"deletion": [], "insertion": []} for m in names}
    curves = {m: {"deletion": [], "insertion": []} for m in names}
    for i, (path, _) in enumerate(items):
        x = transform(Image.open(path).convert("RGB"))[None].to(device)
        blurred = gaussian_blur(x, kernel_size=51, sigma=20.0)
        zeros = torch.zeros_like(x)                      # 0 after normalisation = dataset-mean colour
        for m in names:
            if m == "random":
                cam, target = random_map(ex.grid, rng), int(ex.predict(x).argmax())
            else:
                cam, target, _ = ex.explain(x, m)        # explain the model's own prediction
            order = patch_order(cam)
            d = curve(ex, perturbation_batch(x, x, zeros, order, patch), target)
            ins = curve(ex, perturbation_batch(x, blurred, x, order, patch), target)
            res[m]["deletion"].append(auc(d))
            res[m]["insertion"].append(auc(ins))
            curves[m]["deletion"].append(d)
            curves[m]["insertion"].append(ins)
        if (i + 1) % 50 == 0:
            print(f"  faithfulness {i + 1}/{len(items)}")
    summary = {m: {k: (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) for k, v in r.items()}
               for m, r in res.items()}
    return summary, {m: {k: np.mean(v, 0) for k, v in c.items()} for m, c in curves.items()}


def pointing_game(ex, transform, device, items, n_mosaics, seed=0):
    by_class = {}
    for p, c in items:
        by_class.setdefault(c, []).append(p)
    rng = random.Random(seed)
    scores = {m: [] for m in METHODS}
    example = None
    for k in range(n_mosaics):
        classes = rng.sample(sorted(by_class), 4)
        tiles = [transform(Image.open(rng.choice(by_class[c])).convert("RGB")) for c in classes]
        tiles = [F.avg_pool2d(t[None], 2)[0] for t in tiles]   # 224 -> 112
        x = torch.cat([torch.cat(tiles[:2], 2), torch.cat(tiles[2:], 2)], 1)[None].to(device)
        g = ex.grid[0] // 2
        for q, c in enumerate(classes):
            r0, c0 = (q // 2) * g, (q % 2) * g
            for m in METHODS:
                cam, _, _ = ex.explain(x, m, target=c)
                scores[m].append(cam[r0:r0 + g, c0:c0 + g].sum() / max(cam.sum(), 1e-12))
            if k == 0 and q == 0:
                example = (x, c)
    return {m: (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) for m, v in scores.items()}, example


def randomization(model_name, ex, transform, device, items):
    """Cascading randomisation from the classifier head down to the first block."""
    sd = {k: v.clone() for k, v in ex.model.state_dict().items()}
    depth = len(ex.model.blocks)
    stages = [("head", [])] + [(f"blocks {b}-{depth - 1}", list(range(b, depth))) for b in
                                (depth - 1, depth * 3 // 4, depth // 2, 0)]
    xs = [transform(Image.open(p).convert("RGB"))[None].to(device) for p, _ in items]
    base = {m: [] for m in METHODS}
    targets = []
    for x in xs:
        for m in METHODS:
            cam, t, _ = ex.explain(x, m)
            base[m].append(cam.ravel())
        targets.append(t)
    out = {m: {} for m in METHODS}
    for name, blocks in stages:
        model = timm.create_model(model_name, pretrained=False).to(device)
        model.load_state_dict(sd)
        torch.manual_seed(0)
        with torch.no_grad():
            for mod in [model.head] + [model.blocks[b] for b in blocks]:
                for p in mod.parameters():   # same scale, destroyed content
                    p.copy_(torch.randn_like(p) * (p.std() if p.numel() > 1 else 1.0))
        rex = ViTExplainer(model)
        for m in METHODS:
            rhos = [spearmanr(base[m][i], rex.explain(x, m, targets[i])[0].ravel()).statistic
                    for i, x in enumerate(xs)]
            out[m][name] = float(np.nanmean(rhos))
    return out


@torch.no_grad()
def token_norms(ex, x, layer):
    """Patch-token norms at the output of block `layer` (artifacts live in the middle layers, not the last)."""
    out = []
    h = ex.model.blocks[layer].register_forward_hook(lambda m, i, o: out.append(o[0, ex.n_prefix:].norm(dim=-1)))
    try:
        ex.predict(x)
    finally:
        h.remove()
    return out[0].cpu().numpy()


def artifacts(ex, transform, device, items, rng, ratio=3.0):
    """Artifact tokens = patch tokens whose mid-layer norm exceeds `ratio` x the image median.
    Measures (a) how much relevance each method puts on them and (b) whether they actually matter:
    probability drop when only those patches are deleted vs. the same number of random patches."""
    layer = 2 * len(ex.model.blocks) // 3
    patch = ex.model.patch_embed.patch_size[0]
    share = {m: [] for m in METHODS}
    frac, drop_art, drop_rand, worst = [], [], [], (0, None)
    for path, _ in items:
        x = transform(Image.open(path).convert("RGB"))[None].to(device)
        norms = token_norms(ex, x, layer)
        art = norms > ratio * np.median(norms)
        if not art.any():
            continue
        frac.append(art.mean())
        for m in METHODS:
            cam = ex.explain(x, m)[0].ravel()
            share[m].append(cam[art].sum() / max(cam.sum(), 1e-12))
        k = int(art.sum())
        rand_idx = rng.choice(np.flatnonzero(~art), k, replace=False)
        g = ex.grid[0]
        masks = torch.zeros(2, 1, g, g, device=device)
        masks[0].view(-1)[torch.as_tensor(np.flatnonzero(art), device=device)] = 1
        masks[1].view(-1)[torch.as_tensor(rand_idx, device=device)] = 1
        masks = F.interpolate(masks, scale_factor=patch, mode="nearest")
        with torch.no_grad():
            probs = ex.predict(torch.cat([x, x * (1 - masks)])).softmax(-1)
        t = int(probs[0].argmax())
        drop_art.append(float(probs[0, t] - probs[1, t]))
        drop_rand.append(float(probs[0, t] - probs[2, t]))
        if norms.max() / np.median(norms) > worst[0]:
            worst = (norms.max() / np.median(norms), (path, norms))
    return {"layer": layer, "images_with_artifacts": len(frac), "of": len(items),
            "artifact_token_fraction": float(np.mean(frac)) if frac else 0.0,
            "relevance_share_on_artifacts": {m: float(np.mean(v)) if v else None for m, v in share.items()},
            "p_drop_deleting_artifacts": float(np.mean(drop_art)) if frac else None,
            "p_drop_deleting_same_n_random": float(np.mean(drop_rand)) if frac else None}, worst[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/imagenette2-320/val")
    ap.add_argument("--model", default="vit_base_patch16_224")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--mosaics", type=int, default=100)
    ap.add_argument("--n_sanity", type=int, default=20)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)

    ex, transform, device = load(args.model)
    items = sample_images(args.data, args.n)
    rng = np.random.default_rng(0)
    acc = np.mean([int(ex.predict(transform(Image.open(p).convert("RGB"))[None].to(device)).argmax()) == c
                   for p, c in items[:200]])
    print(f"top-1 accuracy on 200 Imagenette images: {acc:.3f}")

    print("1/4 faithfulness");  faith, curves = faithfulness(ex, transform, device, items, rng)
    print("2/4 pointing game"); point, example = pointing_game(ex, transform, device, items, args.mosaics)
    print("3/4 randomisation"); rand = randomization(args.model, ex, transform, device, items[: args.n_sanity])
    print("4/4 artifacts");     arts, worst = artifacts(ex, transform, device, items[:200], rng)

    results = {"model": args.model, "n_images": len(items), "top1_sample": float(acc), "faithfulness": faith,
               "pointing_game": point, "randomization_spearman": rand, "artifacts": arts}
    (out / "results.json").write_text(json.dumps(results, indent=2))

    # --- figures ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.linspace(0, 1, STEPS + 1)
    for ax, k in zip(axes, ("deletion", "insertion")):
        for m, c in curves.items():
            ax.plot(xs, c[k], label=f"{m} (AUC {faith[m][k][0]:.3f})", ls="--" if m == "random" else "-")
        ax.set(title=f"{k} ({'lower' if k == 'deletion' else 'higher'} is better)",
               xlabel="fraction of patches", ylabel="p(target)")
        ax.legend()
    fig.tight_layout(); fig.savefig(out / "deletion_insertion.png", dpi=110); plt.close(fig)

    x, c = example
    img = denorm(transform, x[0])
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    axes[0].imshow(img); axes[0].set_title(f"mosaic, explaining class {c} (top-left)")
    for ax, m in zip(axes[1:], METHODS):
        ax.imshow(overlay(img, ex.explain(x, m, target=c)[0])); ax.set_title(m)
    for ax in axes: ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "pointing_game_example.png", dpi=110); plt.close(fig)

    if worst is not None:
        path, norms = worst
        xw = transform(Image.open(path).convert("RGB"))[None].to(device)
        imgw = denorm(transform, xw[0])
        fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
        axes[0].imshow(imgw); axes[0].set_title("input")
        axes[1].imshow(norms.reshape(ex.grid), cmap="magma"); axes[1].set_title(f"token norm (block {arts['layer']})")
        for ax, m in zip(axes[2:], METHODS):
            ax.imshow(overlay(imgw, ex.explain(xw, m)[0])); ax.set_title(m)
        for ax in axes: ax.axis("off")
        fig.tight_layout(); fig.savefig(out / "artifacts.png", dpi=110); plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
