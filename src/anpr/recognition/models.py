"""Trainable plate recognisers and a checkpoint-backed :class:`PlateRecognizer`.

CRNN (Shi et al., 2015): a VGG-style CNN shrinks a ``32 x 128`` crop to one row of 32 column
features (height 32 -> 1, width 128 -> 32), a 2-layer BiLSTM gives each column context from
its neighbours, and a linear layer scores the 37 classes (blank + 36 characters) per column.
Training uses CTC loss, which needs only the plate string, not character positions.

Known limitation: collapsing the height to one row folds the two rows of a square plate onto
the same columns, so CRNN cannot read two-row plates in order.

SVTRv2-T (Du et al., ICCV 2025): a 3-stage encoder (convolutional mixing for local character
strokes, then global self-attention across the whole plate) on a ``32 x 128`` crop gives a
``256 x 4 x 32`` feature map; the RCTC head learns, per column, an attention over the 4 rows
(instead of CRNN's fixed pooling) and classifies it with CTC. The model code is vendored from
OpenOCR unmodified; the weights start from OpenOCR's English model (Union14M-L-Filter, 3.2 M
real text images), including the classifier rows of our 36 characters + blank.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from anpr.recognition.codec import BLANK, CHARSET, ctc_greedy_decode
from anpr.recognition.data import to_input
from anpr.recognition.pseudo_label import EngineReading


def _conv(cin: int, cout: int, kernel=3, padding=1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=padding, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class CRNN(nn.Module):
    """CNN + BiLSTM + CTC head for ``(B, 3, 32, W)`` inputs; outputs ``(B, W/4, classes)``.

    Args:
        num_classes: Characters + 1 (the CTC blank).
        hidden: BiLSTM hidden size per direction.
    """

    def __init__(self, num_classes: int = len(CHARSET) + 1, hidden: int = 256) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            _conv(3, 64),
            nn.MaxPool2d(2, 2),  # 16 x W/2
            _conv(64, 128),
            nn.MaxPool2d(2, 2),  # 8 x W/4
            _conv(128, 256),
            _conv(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # 4 x W/4
            _conv(256, 384),
            _conv(384, 384),
            nn.MaxPool2d((2, 1), (2, 1)),  # 2 x W/4
            _conv(384, 384, kernel=(2, 1), padding=0),  # 1 x W/4
        )
        self.rnn = nn.LSTM(384, hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-column class logits ``(B, T, classes)``."""
        f = self.cnn(x).squeeze(2)  # (B, C, T)
        f, _ = self.rnn(f.permute(2, 0, 1))  # (T, B, 2H)
        return self.head(f).permute(1, 0, 2)


#: SVTRv2-T encoder settings (OpenOCR ``svtrv2_tiny`` config).
SVTRV2_TINY = {
    "use_pos_embed": False,
    "out_channels": 256,
    "dims": [64, 128, 256],
    "depths": [3, 6, 3],
    "num_heads": [2, 4, 8],
    "mixer": [
        ["Conv", "Conv", "Conv"],
        ["Conv", "Conv", "Conv", "FGlobal", "Global", "Global"],
        ["Global", "Global", "Global"],
    ],
    "local_k": [[5, 5], [5, 5], [-1, -1]],
    "sub_k": [[1, 1], [2, 1], [-1, -1]],
    "last_stage": False,
    "feat2d": True,
}


class SVTRv2CTC(nn.Module):
    """SVTRv2 encoder + RCTC head returning per-column logits ``(B, W/4, classes)``.

    OpenOCR's head returns softmax probabilities in eval mode; this wrapper always returns
    logits so training (CTC loss) and inference share one code path.
    """

    def __init__(self, num_classes: int = len(CHARSET) + 1, encoder: Dict = SVTRV2_TINY) -> None:
        super().__init__()
        from anpr.recognition.third_party.openocr.rctc_decoder import RCTCDecoder
        from anpr.recognition.third_party.openocr.svtrv2_lnconv_two33 import SVTRv2LNConvTwo33

        self.encoder = SVTRv2LNConvTwo33(**encoder)
        self.decoder = RCTCDecoder(in_channels=self.encoder.out_channels, out_channels=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-column class logits ``(B, T, classes)``."""
        d = self.decoder
        f = self.encoder(x)  # (B, C, H, W)
        b, c, h, w = f.shape
        f = d.w_atten_block(f.permute(0, 2, 3, 1).reshape(-1, w, c))
        f = f.reshape(b, h, w, c).permute(0, 3, 1, 2)
        k, v = d.fc_kv(f.flatten(2).transpose(1, 2)).reshape(b, h * w, 2, c).permute(2, 0, 3, 1)
        attn = (d.char_token.expand(b, 1, c) @ k).reshape(b, 1, h, w).softmax(2)  # over rows
        feats = (attn.permute(0, 3, 1, 2) @ v.reshape(b, c, h, w).permute(0, 3, 2, 1)).squeeze(2)
        return d.fc(feats)


def load_openocr_pretrained(model: SVTRv2CTC, path: Path, symbol_dict: Path) -> Dict[str, int]:
    """Initialise ``model`` from an OpenOCR SVTRv2 checkpoint (tensors only, safe load).

    The encoder and the RCTC head are copied; the classifier keeps the rows of the blank and of
    each character of :data:`CHARSET` (OpenOCR puts the blank at index 0, then its dictionary).
    The checkpoint's training-only SMTR branch is ignored.

    Returns:
        Counts of loaded and skipped tensors.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    symbols = Path(symbol_dict).read_text(encoding="utf-8").splitlines()
    rows = [BLANK] + [symbols.index(ch) + 1 for ch in CHARSET]
    own = model.state_dict()
    loaded = skipped = 0
    for key, tensor in state.items():
        if key.startswith("decoder.ctc_decoder."):
            key = "decoder." + key[len("decoder.ctc_decoder.") :]
            if key in ("decoder.fc.weight", "decoder.fc.bias"):
                tensor = tensor[rows]
        if key in own and own[key].shape == tensor.shape:
            own[key] = tensor
            loaded += 1
        else:
            skipped += 1
    model.load_state_dict(own)
    return {"loaded": loaded, "skipped": skipped}


#: Model name -> constructor taking the checkpoint's ``config`` dict.
REGISTRY = {
    "crnn": lambda cfg: CRNN(hidden=cfg.get("hidden", 256)),
    "svtrv2": lambda cfg: SVTRv2CTC(),
}


def build_model(name: str, config: Dict) -> nn.Module:
    """Instantiate a registered recogniser architecture."""
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](config)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CheckpointRecognizer:
    """Run a trained checkpoint (``train_ocr.py`` output) as a :class:`PlateRecognizer`."""

    def __init__(self, checkpoint, device: str = "cuda", half: bool = False) -> None:
        ckpt = (
            checkpoint
            if isinstance(checkpoint, dict)
            else torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        self.config = ckpt["config"]
        self.size: Tuple[int, int] = tuple(self.config["size"])
        self.charset: str = self.config.get("charset", CHARSET)
        self.device = torch.device(device)
        self.half = half and self.device.type == "cuda"
        self.model = build_model(ckpt["model"], self.config)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        if self.half:
            self.model.half()
        self.name = self.config.get("display_name", ckpt["model"].upper())

    @classmethod
    def openocr_pretrained(
        cls,
        weights: Path = Path("weights/pretrained/svtrv2_tiny_u14m_en.pth"),
        symbols: Path = Path("weights/pretrained/EN_symbol_dict.txt"),
        device: str = "cuda",
    ) -> CheckpointRecognizer:
        """OpenOCR's English SVTRv2-T restricted to the plate alphabet (no fine-tuning)."""
        model = SVTRv2CTC()
        load_openocr_pretrained(model, weights, symbols)
        config = {"size": [32, 128], "charset": CHARSET, "display_name": "SVTRv2-T (zero-shot)"}
        state = {"model": "svtrv2", "config": config, "state_dict": model.state_dict()}
        return cls(state, device)

    @torch.inference_mode()
    def recognize(self, crops: Sequence[np.ndarray]) -> List[EngineReading]:
        """Read a batch of BGR crops."""
        if not crops:
            return []
        x = torch.from_numpy(np.stack([to_input(c, self.size) for c in crops])).to(self.device)
        logits = self.model(x.half() if self.half else x).float()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        decoded = ctc_greedy_decode(logits.cpu().numpy(), self.charset)
        return [EngineReading(t, c) for t, c in decoded]

    def benchmark(self, crops: Sequence[np.ndarray], batch: int, repeats: int = 20) -> float:
        """Mean milliseconds per crop when reading ``batch`` crops at once."""
        sample = list(crops[:batch]) * (batch // max(len(crops[:batch]), 1) or 1)
        sample = sample[:batch]
        self.recognize(sample)
        t0 = time.perf_counter()
        for _ in range(repeats):
            self.recognize(sample)
        return 1000 * (time.perf_counter() - t0) / (repeats * len(sample))
