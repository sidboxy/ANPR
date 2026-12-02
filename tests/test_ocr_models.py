import numpy as np
import pandas as pd
import pytest
import torch

from anpr.recognition.codec import BLANK, CHARSET, ctc_greedy_decode, encode, pad_targets
from anpr.recognition.data import (
    AugmentConfig,
    PlateCropDataset,
    jitter_box,
    source_balanced_weights,
    to_input,
)
from anpr.recognition.models import (
    CRNN,
    CheckpointRecognizer,
    SVTRv2CTC,
    build_model,
    load_openocr_pretrained,
)

# --- codec ---------------------------------------------------------------------------------


def test_encode_and_targets():
    assert encode("0A") == [1, 11]
    flat, lengths = pad_targets(["01", "Z"])
    assert flat.tolist() == [1, 2, 36] and lengths.tolist() == [2, 1]
    with pytest.raises(ValueError):
        encode("a")


def test_ctc_greedy_decode_merges_repeats_and_blanks():
    steps = [1, 1, BLANK, 1, 11, 11, BLANK]  # "0", "0" (after a blank), "A"
    logits = np.full((1, len(steps), len(CHARSET) + 1), -10.0)
    logits[0, np.arange(len(steps)), steps] = 10.0
    ((text, conf),) = ctc_greedy_decode(logits)
    assert text == "00A" and conf > 0.99


# --- data ----------------------------------------------------------------------------------


def test_jitter_box_stays_inside_and_covers_plate():
    rng = np.random.default_rng(0)
    cfg = AugmentConfig()
    for _ in range(200):
        x1, y1, x2, y2 = jitter_box((20, 10, 120, 40), 140, 50, rng, cfg)
        assert 0 <= x1 < x2 <= 140 and 0 <= y1 < y2 <= 50
        assert x1 <= 20 + 0.03 * 100 + 1 and x2 >= 120 - 0.03 * 100 - 1  # never cut deeply


def test_to_input_range_and_shape():
    x = to_input(np.full((30, 90, 3), 255, np.uint8), (32, 128))
    assert x.shape == (3, 32, 128) and x.dtype == np.float32 and np.allclose(x, 1.0)


def test_source_balanced_weights():
    w = source_balanced_weights(["a", "a", "a", "b"])
    assert w[:3].sum() == pytest.approx(w[3])


def test_dataset_train_and_eval(tmp_path):
    import cv2

    (tmp_path / "c").mkdir()
    cv2.imwrite(str(tmp_path / "c" / "x.jpg"), np.full((40, 120, 3), 200, np.uint8))
    rows = pd.DataFrame(
        {
            "crop_path": ["c/x.jpg"],
            "box_x1": [20.0],
            "box_y1": [8.0],
            "box_x2": [100.0],
            "box_y2": [32.0],
            "text": ["51A69172"],
            "source": ["carlong"],
        }
    )
    for train in (False, True):
        image, text = PlateCropDataset(rows, tmp_path, train=train)[0]
        assert image.shape == (3, 32, 128) and text == "51A69172"


# --- models --------------------------------------------------------------------------------


def test_crnn_output_shape():
    assert CRNN()(torch.zeros(2, 3, 32, 128)).shape == (2, 32, len(CHARSET) + 1)


def test_build_model_unknown():
    with pytest.raises(KeyError):
        build_model("nope", {})


def test_svtrv2_pretrained_loader_maps_classifier_rows(tmp_path):
    model = SVTRv2CTC().eval()
    symbols = list("0123456789abcdefghijklmnopqrstuvwxyz") + list(CHARSET[10:]) + ["!"]
    (tmp_path / "dict.txt").write_text("\n".join(symbols), encoding="utf-8")
    state = {f"encoder.{k}": v.clone() for k, v in model.encoder.state_dict().items()}
    for k, v in model.decoder.state_dict().items():
        state[f"decoder.ctc_decoder.{k}"] = v.clone()
    n_out = len(symbols) + 1
    state["decoder.ctc_decoder.fc.weight"] = torch.arange(n_out).float()[:, None].repeat(1, 256)
    state["decoder.ctc_decoder.fc.bias"] = torch.arange(n_out).float()
    state["decoder.gtc_decoder.extra"] = torch.zeros(3)  # training-only branch: skipped
    torch.save({"state_dict": state}, tmp_path / "ckpt.pth")

    counts = load_openocr_pretrained(model, tmp_path / "ckpt.pth", tmp_path / "dict.txt")
    assert counts["skipped"] == 1
    bias = model.decoder.fc.bias.tolist()
    assert bias[0] == 0  # blank
    assert bias[1] == 1  # "0" is symbol 0 -> row 1
    assert bias[11] == symbols.index("A") + 1  # upper-case letters, not lower-case


def test_svtrv2_logits_match_openocr_head():
    model = SVTRv2CTC().eval()
    x = torch.randn(2, 3, 32, 128)
    with torch.no_grad():
        ours = model(x).softmax(-1)
        reference = model.decoder(model.encoder(x))  # OpenOCR returns probabilities in eval
    assert ours.shape == (2, 32, len(CHARSET) + 1)
    assert torch.allclose(ours, reference, atol=1e-6)


def test_checkpoint_recognizer_reads_crops():
    model = CRNN()
    ckpt = {"model": "crnn", "config": {"size": [32, 128]}, "state_dict": model.state_dict()}
    rec = CheckpointRecognizer(ckpt, device="cpu")
    readings = rec.recognize([np.zeros((30, 100, 3), np.uint8)] * 2)
    assert len(readings) == 2 and all(isinstance(r.text, str) for r in readings)
    assert rec.recognize([]) == []
