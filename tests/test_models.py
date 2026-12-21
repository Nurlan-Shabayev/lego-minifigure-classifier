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
