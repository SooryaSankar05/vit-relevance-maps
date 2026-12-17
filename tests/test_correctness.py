"""Checks that the instrumentation is faithful to the model, independent of any pretrained weights."""
import sys
from pathlib import Path

import numpy as np
import pytest
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explain import METHODS, ViTExplainer  # noqa: E402


def tiny(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    return timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=10).to(dtype).eval()


@pytest.fixture
def x():
    torch.manual_seed(1)
    return torch.randn(1, 3, 224, 224)


def test_hooks_do_not_change_the_model(x):
    ref = tiny()                       # fused attention, no hooks
    ex = ViTExplainer(tiny())          # explicit attention + hooks, same weights
    with torch.no_grad():
        assert torch.allclose(ref(x), ex.forward(x), atol=1e-5)


def test_attention_is_captured_and_is_a_softmax(x):
    model = tiny()
    ex = ViTExplainer(model)
    with torch.no_grad():
        ex.forward(x)
    assert len(ex._attn) == len(model.blocks)
    n = 1 + 14 * 14
    for a in ex._attn:
        assert a.shape == (1, model.blocks[0].attn.num_heads, n, n)
        assert torch.allclose(a.sum(-1), torch.ones(()), atol=1e-5)
        assert (a >= 0).all()


def test_attention_gradient_matches_finite_differences(x):
    """d logit / d A from autograd must equal the numerical derivative when A itself is perturbed."""
    model = tiny(dtype=torch.float64)
    ex = ViTExplainer(model)
    x = x.double()
    k, target, eps = 5, 3, 1e-6
    logits = ex.forward(x)
    grad = torch.autograd.grad(logits[0, target], ex._attn[k])[0]
    direction = torch.randn_like(grad)

    def logit_with_perturbed_attn(e):
        h = model.blocks[k].attn.attn_drop.register_forward_hook(lambda m, i, o: o + e * direction)
        try:
            with torch.no_grad():
                return ex.forward(x)[0, target].item()
        finally:
            h.remove()

    numeric = (logit_with_perturbed_attn(eps) - logit_with_perturbed_attn(-eps)) / (2 * eps)
    analytic = (grad * direction).sum().item()
    assert numeric == pytest.approx(analytic, rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("method", METHODS)
def test_maps_are_valid(method, x):
    ex = ViTExplainer(tiny())
    cam, target, _ = ex.explain(x, method)
    assert cam.shape == (14, 14) and np.isfinite(cam).all()
    assert cam.min() == pytest.approx(0) and cam.max() == pytest.approx(1)


def test_class_sensitivity(x):
    """Class-specific methods must change with the target; rollout must not (it never sees the class)."""
    ex = ViTExplainer(tiny())
    for method, should_differ in [("rollout", False), ("chefer", True), ("gradcam", True)]:
        a, _, _ = ex.explain(x, method, target=0)
        b, _, _ = ex.explain(x, method, target=7)
        assert (not np.allclose(a, b)) == should_differ, method


def test_rollout_identity_for_uniform_tokens():
    """With identical tokens attention is uniform, so rollout must spread relevance evenly over patches."""
    ex = ViTExplainer(tiny())
    n = 197
    attn = [torch.full((1, 3, n, n), 1.0 / n) for _ in range(4)]
    rel = ex._rollout(attn)[0, 1:]
    assert torch.allclose(rel, rel[0].expand_as(rel), atol=1e-6)


@pytest.mark.parametrize("name", ["beit_base_patch16_224", "deit_tiny_distilled_patch16_224"])
def test_models_not_classifying_from_cls_are_rejected(name):
    """BEiT averages the patch tokens and distilled DeiT averages two heads: the CLS row would explain the wrong thing."""
    ViTExplainer(tiny())                                         # CLS-token ViT: accepted
    with pytest.raises(ValueError, match="not supported"):
        ViTExplainer(timm.create_model(name, pretrained=False, num_classes=10))


def test_cli_reports_a_missing_image(tmp_path):
    """Wildcards are expanded by explain.py itself (Windows shells do not); no match is a one-line error."""
    import subprocess
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "explain.py"),
                        "--image", str(tmp_path / "*.jpg")], capture_output=True, text=True)
    assert r.returncode == 2 and "image not found" in r.stderr and "Traceback" not in r.stderr
