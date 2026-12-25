import pandas as pd
import pytest
from PIL import Image

from minifig.data import base_number, build_table, split_table
from minifig.dataset import PadToSquare, eval_transform, load_image


@pytest.mark.parametrize(
    ("number", "expected"),
    [("OLD009", "old009"), ("OLD009A", "old009"), ("sw0001a", "sw0001"), ("cty1234", "cty1234"), (None, "id7")],
)
def test_base_number_groups_variants(number, expected):
    assert base_number(number, "id7") == expected


def _table(n_groups=60, n_classes=4):
    rows = []
    for g in range(n_groups):
        for _ in range(1 + g % 2):
            rows.append({"id": len(rows), "label": g % n_classes, "group": f"g{g}"})
    return pd.DataFrame(rows)


def test_group_split_keeps_variants_together():
    out = split_table(_table(), how="group")
    assert set(out["split"]) == {"train", "valid", "test"}
    assert (out.groupby("group")["split"].nunique() == 1).all()


def test_random_split_shares():
    out = split_table(_table(200), how="random")
    shares = out["split"].value_counts(normalize=True)
    assert abs(shares["test"] - 0.15) < 0.03
    assert abs(shares["valid"] - 0.15) < 0.03


def test_build_table_keeps_top_k_with_images(tmp_path):
    (tmp_path / "images").mkdir()
    meta = []
    for i, cat in enumerate(["A"] * 3 + ["B"] * 2 + ["C"]):
        rel = f"images/{i}.jpg"
        Image.new("RGB", (4, 6)).save(tmp_path / rel)
        meta.append({"id": i, "minifig_number": f"x{i:03d}", "name": "n", "category": cat, "img_local_path": rel})
    meta.append({"id": 9, "minifig_number": "x9", "name": "n", "category": "A", "img_local_path": "images/none.jpg"})
    out = build_table(pd.DataFrame(meta), top_k=2, raw_dir=tmp_path)
    assert sorted(out["category"].unique()) == ["A", "B"]
    assert len(out) == 5
    assert out.groupby("category")["label"].first().to_dict() == {"A": 0, "B": 1}


def test_pad_to_square_keeps_aspect():
    img = PadToSquare()(Image.new("RGB", (30, 90), (255, 0, 0)))
    assert img.size == (90, 90)
    assert img.getpixel((0, 45)) == (255, 255, 255)
    assert img.getpixel((45, 45)) == (255, 0, 0)


def test_transparent_png_gets_white_background(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGBA", (5, 5), (0, 0, 0, 0)).save(path)
    assert load_image(path).getpixel((2, 2)) == (255, 255, 255)


def test_eval_transform_shape_and_normalization():
    x = eval_transform(64)(Image.new("RGB", (20, 50), (255, 255, 255)))
    assert tuple(x.shape) == (3, 64, 64)
    assert x.max() > 1.5  # white after ImageNet normalization


def _meta_with_themes(tmp_path, counts):
    (tmp_path / "images").mkdir(exist_ok=True)
    meta, i = [], 0
    for theme, n in counts.items():
        for _ in range(n):
            rel = f"images/{i}.jpg"
            Image.new("RGB", (4, 6)).save(tmp_path / rel)
            meta.append({"id": i, "minifig_number": f"x{i:04d}", "name": "n", "category": theme, "img_local_path": rel})
            i += 1
    return pd.DataFrame(meta)


def test_other_class_and_held_out_themes(tmp_path):
    counts = {"A": 30, "B": 25, "C": 20, "The Lord of the Rings": 16, "E": 18, "F": 17, "G": 5}
    meta = _meta_with_themes(tmp_path, counts)
    out = build_table(meta, top_k=3, raw_dir=tmp_path, other=True, holdout_count=2, seed=0)

    labels = out[out.label >= 0].drop_duplicates("label").sort_values("label")["category"].tolist()
    assert labels == ["A", "B", "C", "Other theme"]
    held = set(out.loc[out.label == -1, "theme"])
    assert "The Lord of the Rings" in held and len(held) == 2
    assert "G" not in held  # too few photos to be held out
    other_themes = set(out.loc[out.category == "Other theme", "theme"])
    assert other_themes.isdisjoint(held) and "G" in other_themes

    split = split_table(out, how="group")
    assert (split.loc[split.label == -1, "split"] == "unknown").all()
    assert set(split.loc[split.label >= 0, "split"]) == {"train", "valid", "test"}


def test_other_class_is_capped(tmp_path):
    meta = _meta_with_themes(tmp_path, {"A": 10, "B": 10, "C": 20, "D": 20})
    out = build_table(meta, top_k=1, raw_dir=tmp_path, other=True, holdout_count=0, other_max=15)
    assert (out.category == "Other theme").sum() == 15
