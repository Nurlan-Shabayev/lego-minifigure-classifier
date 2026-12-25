import pytest
import torch

from minifig.models import ARCHS, build_model, head_parameters, set_backbone_trainable


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_head_has_right_size(arch):
    model = build_model(arch, 7, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, 7)


def test_freeze_leaves_only_head_trainable():
    model = build_model("resnet18", 3, pretrained=False)
    set_backbone_trainable(model, "resnet18", False)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in head_parameters(model, "resnet18")}


def test_grad_cam_gives_a_normalised_map():
    from PIL import Image

    from minifig.gradcam import grad_cam
    from minifig.models import build_model
    from minifig.predict import Predictor

    for arch in ("resnet18", "convnext_tiny"):
        predictor = Predictor(build_model(arch, 3, pretrained=False), ["A", "B", "C"], 64)
        image = Image.new("RGB", (40, 80), (200, 30, 30))
        cam, idx, p = grad_cam(predictor, image)
        assert cam.shape == (64, 64)
        assert 0 <= cam.min() and cam.max() <= 1
        assert 0 <= idx < 3 and 0 < p <= 1
