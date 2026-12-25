"""Train a classifier on the saved splits.

    python -m minifig.train --arch resnet18 --mode probe      # frozen backbone, head only
    python -m minifig.train --arch resnet18 --mode finetune   # head warm-up, then all layers

Each run is saved to artifacts/runs/<name>.pt with the epoch that had the best
validation macro F1. The test split is not touched here.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from minifig import config
from minifig.dataset import MinifigDataset, eval_transform, train_transform
from minifig.models import ARCHS, build_model, head_parameters, set_backbone_trainable


@dataclass
class TrainConfig:
    arch: str = "resnet18"
    mode: str = "finetune"
    epochs: int = 12
    warmup_epochs: int = 2
    batch_size: int = 32
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    class_weights: bool = True
    image_size: int = config.IMAGE_SIZE
    patience: int = 4
    workers: int = 2
    pretrained: bool = True
    seed: int = config.RANDOM_STATE
    name: str = ""

    def run_name(self) -> str:
        if self.name:
            return self.name
        suffix = "" if self.seed == config.RANDOM_STATE else f"_seed{self.seed}"
        return f"{self.arch}_{self.mode}{suffix}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_splits() -> tuple[pd.DataFrame, list[str]]:
    """The labelled rows and their class names. Held-out themes (label -1) are left out."""
    table = pd.read_csv(config.SPLITS_FILE)
    table = table[table["label"] >= 0]
    labels = table.drop_duplicates("label").sort_values("label")["category"].tolist()
    return table, labels


def make_loader(table: pd.DataFrame, transform, cfg: TrainConfig, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        MinifigDataset(table, transform),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.workers,
        persistent_workers=cfg.workers > 0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def balanced_weights(labels: pd.Series, n_classes: int) -> torch.Tensor:
    """Square root of inverse frequency. Helps small themes without flipping the balance."""
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = np.sqrt(counts.sum() / (n_classes * np.maximum(counts, 1)))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def _set_mode(model: nn.Module, arch: str, backbone_frozen: bool) -> None:
    """With a frozen backbone, BatchNorm statistics stay fixed too."""
    if backbone_frozen:
        model.eval()
        (model.fc if arch.startswith("resnet") else model.classifier).train()
    else:
        model.train()


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None):
    training = optimizer is not None
    total, n = 0.0, 0
    preds, targets = [], []
    use_amp = device.type == "cuda"
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
            total += loss.item() * len(y)
            n += len(y)
            preds.append(logits.argmax(1).cpu())
            targets.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {"loss": total / n, "acc": accuracy_score(t, p), "f1": f1_score(t, p, average="macro")}


def cosine_schedule(optimizer, total_steps: int):
    def factor(step: int) -> float:
        return 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / max(1, total_steps)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = pick_device()
    table, labels = load_splits()
    train_df, valid_df = table[table.split == "train"], table[table.split == "valid"]
    print(f"device {device} | train {len(train_df)} | valid {len(valid_df)} | classes {len(labels)}")

    train_loader = make_loader(train_df, train_transform(cfg.image_size), cfg, shuffle=True)
    valid_loader = make_loader(valid_df, eval_transform(cfg.image_size), cfg, shuffle=False)

    model = build_model(cfg.arch, len(labels), pretrained=cfg.pretrained).to(device)
    weight = balanced_weights(train_df["label"], len(labels)).to(device) if cfg.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    warmup = cfg.epochs if cfg.mode == "probe" else min(cfg.warmup_epochs, cfg.epochs)
    history, best, best_state, stale = [], -1.0, None, 0
    optimizer = scheduler = None

    for epoch in range(1, cfg.epochs + 1):
        frozen = epoch <= warmup
        if epoch == 1:
            set_backbone_trainable(model, cfg.arch, False)
            optimizer = torch.optim.AdamW(
                head_parameters(model, cfg.arch), lr=cfg.lr_head, weight_decay=cfg.weight_decay
            )
            scheduler = cosine_schedule(optimizer, warmup * len(train_loader))
        if epoch == warmup + 1:
            print("unfreezing the backbone")
            set_backbone_trainable(model, cfg.arch, True)
            head = set(map(id, head_parameters(model, cfg.arch)))
            backbone = [p for p in model.parameters() if id(p) not in head]
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone, "lr": cfg.lr_backbone},
                    {"params": head_parameters(model, cfg.arch), "lr": cfg.lr_head / 10},
                ],
                weight_decay=cfg.weight_decay,
            )
            scheduler = cosine_schedule(optimizer, (cfg.epochs - warmup) * len(train_loader))
            stale = 0

        start = time.time()
        _set_mode(model, cfg.arch, frozen)
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, scaler)
        model.eval()
        va = run_epoch(model, valid_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "stage": "head" if frozen else "full",
                **{f"train_{k}": v for k, v in tr.items()},
                **{f"valid_{k}": v for k, v in va.items()},
            }
        )
        print(
            f"epoch {epoch:2d} {'head' if frozen else 'full'} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} "
            f"| valid loss {va['loss']:.3f} acc {va['acc']:.3f} f1 {va['f1']:.3f} | {time.time() - start:.0f}s"
        )

        if va["f1"] > best:
            best, stale = va["f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            stale += 1
            if stale >= cfg.patience and (not frozen or cfg.mode == "probe"):
                print(f"early stop, no gain for {cfg.patience} epochs")
                break

    config.RUN_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": best_state,
        "labels": labels,
        "config": asdict(cfg) | {"name": cfg.run_name()},
        "best_epoch": best_epoch,
        "valid_f1": best,
        "split": _split_kind(table),
    }
    path = config.RUN_DIR / f"{cfg.run_name()}.pt"
    torch.save(checkpoint, path)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(config.REPORT_DIR / f"history_{cfg.run_name()}.csv", index=False)
    print(f"best valid macro F1 {best:.3f} at epoch {best_epoch}, saved {path}")
    return checkpoint


def _split_kind(table: pd.DataFrame) -> str:
    groups = table.groupby("group")["split"].nunique()
    return "group" if (groups <= 1).all() else "random"


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=sorted(ARCHS), default=d.arch)
    p.add_argument("--mode", choices=["probe", "finetune"], default=d.mode)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--warmup-epochs", type=int, default=d.warmup_epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr-head", type=float, default=d.lr_head)
    p.add_argument("--lr-backbone", type=float, default=d.lr_backbone)
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--workers", type=int, default=d.workers)
    p.add_argument("--no-pretrained", action="store_true", help="random init, for tests")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--name", default="", help="run name, default <arch>_<mode>")
    a = p.parse_args(argv)
    return TrainConfig(
        arch=a.arch,
        mode=a.mode,
        epochs=a.epochs,
        warmup_epochs=a.warmup_epochs,
        batch_size=a.batch_size,
        lr_head=a.lr_head,
        lr_backbone=a.lr_backbone,
        label_smoothing=a.label_smoothing,
        class_weights=not a.no_class_weights,
        image_size=a.image_size,
        patience=a.patience,
        workers=a.workers,
        pretrained=not a.no_pretrained,
        seed=a.seed,
        name=a.name,
    )


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
