"""Train a plate recogniser (CRNN from scratch, or SVTRv2-T fine-tuned) with CTC loss.

Batches are source-balanced (NP_1 and CarLongPlate drawn equally often), so the larger but
less diverse CarLongPlate set does not dominate. The kept checkpoint has the best
plate-averaged val accuracy, averaged over sources (see ``validate``).

Example:
    python scripts/train_ocr.py --model crnn --name crnn
    python scripts/train_ocr.py --model crnn --name crnn_np1_only --sources np1
    python scripts/train_ocr.py --model svtrv2 --name svtrv2_t  # from OpenOCR weights

Outputs (in runs/ocr/<name>): best.pt, metrics.csv (per-epoch loss + val accuracy), train.log.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from anpr.recognition.codec import CHARSET, ctc_greedy_decode, pad_targets
from anpr.recognition.data import PlateCropDataset, collate, source_balanced_weights
from anpr.recognition.models import build_model, count_parameters, load_openocr_pretrained

#: Optimiser defaults per model: (learning rate, weight decay). SVTRv2 follows OpenOCR's AdamW
#: recipe (weight decay 0.05) with a fine-tuning learning rate: 5e-4 (OpenOCR's from-scratch
#: rate) overwrote the pretrained features and lost accuracy on unseen CarLongPlate plates.
DEFAULTS = {"crnn": (1e-3, 1e-4), "svtrv2": (2e-4, 0.05)}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--model",
        default="crnn",
        choices=["crnn", "svtrv2"],
        help="Architecture: crnn (from scratch) or svtrv2 (fine-tuned from OpenOCR).",
    )
    p.add_argument("--name", default="crnn", help="Run name; outputs go to <out>/<name>.")
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/ocr"),
        help="OCR dataset folder with manifest_ocr.csv and crops/.",
    )
    p.add_argument(
        "--sources",
        nargs="+",
        default=["np1", "carlong"],
        help="Data sources to train and validate on.",
    )
    p.add_argument("--epochs", type=int, default=60, help="Training epochs.")
    p.add_argument("--batch", type=int, default=128, help="Batch size.")
    p.add_argument("--lr", type=float, default=None, help="Default: 1e-3 CRNN, 2e-4 SVTRv2")
    p.add_argument("--weight-decay", type=float, default=None, help="1e-4 CRNN, 0.05 SVTRv2")
    p.add_argument(
        "--pretrained",
        type=Path,
        default=Path("weights/pretrained/svtrv2_tiny_u14m_en.pth"),
        help="OpenOCR SVTRv2 checkpoint used to initialise --model svtrv2",
    )
    p.add_argument(
        "--symbols",
        type=Path,
        default=Path("weights/pretrained/EN_symbol_dict.txt"),
        help="OpenOCR character dictionary of the pretrained model.",
    )
    p.add_argument("--no-pretrained", action="store_true", help="Train SVTRv2 from scratch")
    p.add_argument("--height", type=int, default=32, help="Input height in pixels.")
    p.add_argument("--width", type=int, default=128, help="Input width in pixels.")
    p.add_argument("--hidden", type=int, default=256, help="CRNN BiLSTM hidden size.")
    p.add_argument("--workers", type=int, default=4, help="Data-loader worker processes.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    p.add_argument(
        "--out", type=Path, default=Path("runs/ocr"), help="Parent folder of the run folders."
    )
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, sources, device):
    """Validation accuracy, and per-crop predictions.

    Accuracy is *plate-averaged* (exact-match rate per plate, averaged over plates) per source,
    and ``val_macro`` is the mean over sources: a car photographed 90 times weighs as much as
    one photographed once, and each country weighs the same. Crop-level accuracy per source is
    reported too (``crop_*``).

    Returns:
        ``(metrics dict, predictions DataFrame)``.
    """
    model.eval()
    preds, texts = [], []
    for images, batch_texts in loader:
        logits = model(images.to(device, non_blocking=True)).float()
        preds += [t for t, _ in ctc_greedy_decode(logits.cpu().numpy())]
        texts += batch_texts
    df = pd.DataFrame({"source": sources, "text": texts, "pred": preds})
    df["hit"] = df["pred"] == df["text"]
    per_plate = df.groupby(["source", "text"])["hit"].mean().groupby("source").mean()
    per_crop = df.groupby("source")["hit"].mean()
    metrics = {f"val_{k}": float(v) for k, v in per_plate.items()}
    metrics["val_macro"] = float(per_plate.mean())
    metrics.update({f"crop_{k}": float(v) for k, v in per_crop.items()})
    return metrics, df


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    run = args.out / args.name
    run.mkdir(parents=True, exist_ok=True)
    log = (run / "train.log").open("w", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    m = pd.read_csv(args.data / "manifest_ocr.csv", keep_default_na=False, dtype={"text": str})
    m = m[m["source"].isin(args.sources)]
    train_rows, val_rows = m[m["split"] == "train"], m[m["split"] == "val"]
    size = (args.height, args.width)
    train_ds = PlateCropDataset(train_rows, args.data, size, train=True)
    val_ds = PlateCropDataset(val_rows, args.data, size, train=False)
    sampler = WeightedRandomSampler(
        source_balanced_weights(train_ds.sources), num_samples=len(train_ds), replacement=True
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_dl = DataLoader(val_ds, batch_size=256, collate_fn=collate, num_workers=0)

    config = {
        "size": list(size),
        "hidden": args.hidden,
        "charset": CHARSET,
        "sources": args.sources,
        "display_name": f"{args.model.upper()} ({'+'.join(args.sources)})",
    }
    model = build_model(args.model, config)
    if args.model == "svtrv2" and not args.no_pretrained:
        counts = load_openocr_pretrained(model, args.pretrained, args.symbols)
        config["pretrained"] = args.pretrained.name
        say(f"initialised from {args.pretrained}: {counts}")
    model.to(device)
    lr, weight_decay = DEFAULTS[args.model]
    lr = args.lr if args.lr is not None else lr
    weight_decay = args.weight_decay if args.weight_decay is not None else weight_decay
    say(
        f"{args.model}: {count_parameters(model) / 1e6:.2f} M params | train {len(train_ds)} "
        f"{train_rows.source.value_counts().to_dict()} | val {len(val_ds)}"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=args.epochs * len(train_dl), pct_start=0.1
    )
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler()

    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for images, texts in train_dl:
            images = images.to(device, non_blocking=True)
            targets, target_lengths = (torch.from_numpy(a) for a in pad_targets(texts))
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
            log_probs = logits.float().log_softmax(-1).permute(1, 0, 2)  # (T, B, C) for CTC
            input_lengths = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
            loss = ctc(log_probs, targets, input_lengths, target_lengths)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val, val_preds = validate(model, val_dl, val_ds.sources, device)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            **val,
            "lr": sched.get_last_lr()[0],
            "seconds": time.perf_counter() - t0,
        }
        history.append(row)
        flag = ""
        if val["val_macro"] > best:
            best = val["val_macro"]
            torch.save(
                {
                    "model": args.model,
                    "config": config,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val": val,
                },
                run / "best.pt",
            )
            val_preds.to_csv(run / "val_predictions_best.csv", index=False)
            flag = "  *best"
        say(
            f"epoch {epoch:3d} loss {row['loss']:.3f} "
            + " ".join(f"{k.split('_', 1)[1]} {100 * v:5.1f}%" for k, v in val.items())
            + f"  {row['seconds']:.0f}s{flag}"
        )
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    val_preds.to_csv(run / "val_predictions_last.csv", index=False)
    say(f"best val macro plate-averaged exact {100 * best:.1f}% -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
