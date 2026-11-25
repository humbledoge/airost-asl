"""Can the sequence model spell a word it has NEVER seen?

Leave-one-word-out test on the existing five-word recordings.
For each word: train on the other four, then spell the held-out word.

Two models are compared:
  raw    - the original model (67 features -> BiLSTM -> 27 outputs).
           It must learn every letter's handshape from the clips, so it
           cannot output a letter that never appears in its training words.
  gated  - the frozen static classifier decides WHICH letter each frame
           shows. A BiLSTM, trained with CTC, learns only WHEN a letter is
           being signed (letter vs. blank/transition). Letters come out in
           order from CTC decoding; no hold timers or word lists are used.

Nothing is saved and no existing checkpoint is touched.

Run:
    python .\\compare_sequence_models.py
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)

from ctc_beam_decoder import beam_decode
from model_utils import build_model
from train_asl_sequence import LETTERS, TO_INDEX, SequenceModel


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sequence_landmarks"
STATIC_MODEL = ROOT / "asl_static_u_updated_600_model.pt"

SEED = 42
EPOCHS = 600
SAMPLE_HZ = 15
BEAM_SIZE = 25

torch.set_num_threads(2)


# --------------------------------------------------------------------------
# Frozen static classifier
# --------------------------------------------------------------------------
static_checkpoint = torch.load(STATIC_MODEL, map_location="cpu", weights_only=True)
if static_checkpoint["preprocessing"] != "wrist_relative_max_distance_v1":
    raise ValueError("Static model preprocessing does not match.")

static_letters = static_checkpoint["letters"]
static_net = build_model(len(static_letters))
static_net.load_state_dict(static_checkpoint["state_dict"])
static_net.eval()
for parameter in static_net.parameters():
    parameter.requires_grad = False

# Position of each A-Z letter in the static model's own class list.
try:
    LETTER_COLUMNS = [static_letters.index(letter) for letter in LETTERS]
except ValueError as error:
    raise ValueError("Static model is missing some A-Z letters.") from error


def static_outputs(raw):
    """Per-frame static-model hidden features and A-Z log-probabilities."""
    shape = torch.from_numpy(raw[:, :63])
    with torch.no_grad():
        hidden = static_net[:4](shape)  # 64 values
        logits = static_net[4](hidden)[:, LETTER_COLUMNS]  # 26 values
        letter_log_probs = logits.log_softmax(dim=-1)
    extras = torch.from_numpy(raw[:, 63:67])  # wrist x, y, size, presence
    return torch.cat((hidden, extras), dim=1), letter_log_probs


# --------------------------------------------------------------------------
# Gated model: LSTM decides WHEN, static classifier decides WHICH
# --------------------------------------------------------------------------
class GateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(68, 64), nn.ReLU())
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True,
            bidirectional=True,
        )
        self.gate = nn.Linear(128, 1)

    def forward(self, x, lengths, letter_log_probs):
        x = self.encoder(x)
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed, batch_first=True)
        g = self.gate(x).squeeze(-1)  # (batch, time)

        # p(blank) = sigmoid(g); p(letter k) = (1 - sigmoid(g)) * static_k
        log_blank = F.logsigmoid(g).unsqueeze(-1)
        log_letter = F.logsigmoid(-g).unsqueeze(-1) + letter_log_probs
        return torch.cat((log_blank, log_letter), dim=-1)  # (batch, time, 27)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_clips():
    clips = []
    for path in sorted(DATA.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if str(data["preprocessing"].item()) != "shape_wrist_size_presence_v1":
                raise ValueError(f"Unexpected preprocessing: {path}")
            features = data["features"].astype(np.float32)
            times = data["timestamps"].astype(np.float64)
            label = str(data["label"].item())

        if (
            features.ndim != 2
            or features.shape[1] != 67
            or not np.isfinite(features).all()
            or len(times) != len(features)
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(f"Invalid clip: {path}")

        grid = np.arange(times[0], times[-1] + 1e-8, 1 / SAMPLE_HZ)
        right = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
        left = np.maximum(right - 1, 0)
        indices = np.where(
            np.abs(times[left] - grid) <= np.abs(times[right] - grid),
            left,
            right,
        )
        raw = np.ascontiguousarray(features[indices])
        gated_input, letter_log_probs = static_outputs(raw)

        clips.append(
            {
                "name": str(path.relative_to(DATA)),
                "label": label,
                "raw": torch.from_numpy(raw),
                "gated_input": gated_input,
                "letter_log_probs": letter_log_probs,
            }
        )
    return clips


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------
def targets_for(clips):
    flat = torch.tensor(
        [TO_INDEX[c] for clip in clips for c in clip["label"]], dtype=torch.long
    )
    sizes = torch.tensor([len(clip["label"]) for clip in clips], dtype=torch.long)
    return flat, sizes


def train_and_predict(kind, train_clips, test_clips):
    torch.manual_seed(SEED)
    targets, target_lengths = targets_for(train_clips)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)

    if kind == "raw":
        model = SequenceModel()
        x = pad_sequence([c["raw"] for c in train_clips], batch_first=True)
        lengths = torch.tensor([len(c["raw"]) for c in train_clips])

        def log_probs_for(inputs, lens, extra=None):
            return model(inputs, lens).log_softmax(dim=-1)
    else:
        model = GateModel()
        x = pad_sequence([c["gated_input"] for c in train_clips], batch_first=True)
        ls = pad_sequence([c["letter_log_probs"] for c in train_clips], batch_first=True)
        lengths = torch.tensor([len(c["gated_input"]) for c in train_clips])

        def log_probs_for(inputs, lens, extra=None):
            return model(inputs, lens, extra)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        if kind == "raw":
            log_probs = log_probs_for(x, lengths)
        else:
            log_probs = log_probs_for(x, lengths, ls)
        loss = criterion(log_probs.transpose(0, 1), targets, lengths, target_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite CTC loss.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

    model.eval()
    predictions = []
    with torch.inference_mode():
        for clip in test_clips:
            if kind == "raw":
                inputs = clip["raw"].unsqueeze(0)
                lens = torch.tensor([len(clip["raw"])])
                log_probs = log_probs_for(inputs, lens)
            else:
                inputs = clip["gated_input"].unsqueeze(0)
                lens = torch.tensor([len(clip["gated_input"])])
                log_probs = log_probs_for(
                    inputs, lens, clip["letter_log_probs"].unsqueeze(0)
                )
            predictions.append(
                beam_decode(log_probs[0].numpy(), LETTERS, beam_size=BEAM_SIZE)
            )
    return float(loss), predictions


def main():
    clips = load_clips()
    if not clips:
        raise RuntimeError("No clips found in sequence_landmarks.")

    words = sorted({c["label"] for c in clips})
    print(f"Loaded {len(clips)} clips; words: {words}")
    print(f"Each model trains {EPOCHS} epochs per fold (a few minutes in total).\n")

    summary = {
        kind: {w: {"correct": 0, "total": 0, "edits": 0, "chars": 0} for w in words}
        for kind in ("raw", "gated")
    }

    for held_word in words:
        train_clips = [c for c in clips if c["label"] != held_word]
        test_clips = [c for c in clips if c["label"] == held_word]
        print(f"=== Held-out word: {held_word} "
              f"({len(test_clips)} clips; trained on {len(train_clips)}) ===")

        for kind in ("raw", "gated"):
            final_loss, predictions = train_and_predict(kind, train_clips, test_clips)
            shown = ", ".join(p or "(blank)" for p in predictions)
            print(f"  {kind:5s} final training loss {final_loss:.3f} | predicted: {shown}")

            for clip, predicted in zip(test_clips, predictions):
                s = summary[kind][held_word]
                s["total"] += 1
                s["correct"] += int(predicted == held_word)
                s["edits"] += edit_distance(predicted, held_word)
                s["chars"] += len(held_word)
        print()

    print("Unseen-word results (the model never trained on that word)")
    print("-" * 64)
    print(f"{'word':8s} {'raw exact':>10s} {'gated exact':>12s} "
          f"{'raw CER':>9s} {'gated CER':>10s}")
    totals = {kind: {"correct": 0, "total": 0, "edits": 0, "chars": 0}
              for kind in ("raw", "gated")}
    for word in words:
        r, g = summary["raw"][word], summary["gated"][word]
        print(f"{word:8s} {r['correct']:>4d}/{r['total']:<5d} "
              f"{g['correct']:>6d}/{g['total']:<5d} "
              f"{r['edits'] / r['chars']:>9.0%} {g['edits'] / g['chars']:>10.0%}")
        for kind, s in (("raw", r), ("gated", g)):
            for key in totals[kind]:
                totals[kind][key] += s[key]

    print("-" * 64)
    for kind in ("raw", "gated"):
        t = totals[kind]
        print(f"{kind:5s} overall: {t['correct']}/{t['total']} exact = "
              f"{t['correct'] / t['total']:.1%}, "
              f"character error rate {t['edits'] / t['chars']:.1%}")

    print(
        "\nNote: only five words from one signer. This tests spelling unseen "
        "words, not other signers or other sessions."
    )


if __name__ == "__main__":
    main()
