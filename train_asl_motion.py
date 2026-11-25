"""Train a small motion classifier for J, Z and the still letters I, D.

Reads:   motion_landmarks/  (made by extract_asl_motion.py)
Writes:  asl_motion_model.pt

Each clip is ONE letter. The model reads the whole clip and predicts which
letter it is. Still I and D clips are the negatives that teach it the
difference between a held handshape and the J / Z motion.

Honest testing: for every letter, the most recently recorded 20% of clips
(at least 3) are held out and NEVER used for training. The accuracy on
those held-out clips is the number to report. Weights are NOT chosen using
those clips, so the result is not tuned to them.

Run:
    python .\\train_asl_motion.py
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "motion_landmarks"
MODEL_PATH = ROOT / "asl_motion_model.pt"

SEED = 42
EPOCHS = 300
SAMPLE_HZ = 15
HELD_OUT_FRACTION = 0.20
MIN_HELD_OUT = 3
MIN_CLIPS_PER_LETTER = 8

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(2)


class MotionModel(nn.Module):
    def __init__(self, number_of_classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(67, 64), nn.ReLU())
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True,
            bidirectional=True,
        )
        self.output = nn.Linear(128, number_of_classes)

    def forward(self, x, lengths):
        x = self.encoder(x)
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed, batch_first=True)

        # Average over the real (unpadded) frames of each clip.
        steps = torch.arange(x.shape[1]).unsqueeze(0)
        mask = (steps < lengths.unsqueeze(1)).unsqueeze(2).float()
        pooled = (x * mask).sum(dim=1) / lengths.unsqueeze(1).float()
        return self.output(pooled)


def load_clips():
    clips = []

    for path in sorted(DATA.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            version = str(data["preprocessing"].item())
            if version != "shape_wrist_size_presence_v1":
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

        if len(label) != 1 or not label.isalpha():
            raise ValueError(f"Label must be one letter: {path}")

        # Same nearest-frame sampling as the word model.
        grid = np.arange(times[0], times[-1] + 1e-8, 1 / SAMPLE_HZ)
        right = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
        left = np.maximum(right - 1, 0)
        indices = np.where(
            np.abs(times[left] - grid) <= np.abs(times[right] - grid),
            left,
            right,
        )

        clips.append(
            {
                "name": str(path.relative_to(DATA)),
                "label": label,
                "features": features[indices],
            }
        )

    return clips


def to_batch(items, to_index):
    x = pad_sequence(
        [torch.from_numpy(item["features"]) for item in items],
        batch_first=True,
    )
    lengths = torch.tensor(
        [len(item["features"]) for item in items], dtype=torch.long
    )
    y = torch.tensor([to_index[item["label"]] for item in items])
    return x, lengths, y


def main():
    clips = load_clips()
    if not clips:
        raise RuntimeError("No clips found. Run extract_asl_motion.py first.")

    letters = sorted({clip["label"] for clip in clips})
    to_index = {letter: i for i, letter in enumerate(letters)}

    print("Clips per letter:", {
        letter: sum(c["label"] == letter for c in clips) for letter in letters
    })

    if len(letters) < 2:
        raise RuntimeError("Need at least two different letters.")

    train, held_out = [], []

    for letter in letters:
        # Folder names start with a timestamp, so sorting by name puts
        # the most recent recordings last.
        group = sorted(
            (c for c in clips if c["label"] == letter),
            key=lambda c: c["name"],
        )
        if len(group) < MIN_CLIPS_PER_LETTER:
            raise RuntimeError(
                f"Letter {letter} has only {len(group)} clips; "
                f"record at least {MIN_CLIPS_PER_LETTER}."
            )
        count = max(MIN_HELD_OUT, round(len(group) * HELD_OUT_FRACTION))
        train.extend(group[:-count])
        held_out.extend(group[-count:])

    print(f"Training clips: {len(train)} | Held-out clips: {len(held_out)}")

    x, lengths, y = to_batch(train, to_index)
    hx, hlengths, hy = to_batch(held_out, to_index)

    model = MotionModel(len(letters))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x, lengths), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        if epoch == 1 or epoch % 25 == 0:
            model.eval()
            with torch.inference_mode():
                accuracy = (model(x, lengths).argmax(1) == y).float().mean()
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | loss {loss.item():.4f} | "
                f"training accuracy {accuracy:.1%}",
                flush=True,
            )

    # Final model (no checkpoint selection using held-out clips).
    model.eval()
    with torch.inference_mode():
        predictions = model(hx, hlengths).argmax(1)

    correct = int((predictions == hy).sum())
    print("\nHeld-out clips (never used for training)")
    print("-" * 60)
    for item, guess in zip(held_out, predictions.tolist()):
        mark = "OK   " if letters[guess] == item["label"] else "WRONG"
        print(f"{mark} {item['name']} | expected {item['label']} | got {letters[guess]}")

    print(f"\nHeld-out accuracy: {correct}/{len(held_out)} = "
          f"{correct / len(held_out):.1%}")

    print("\nConfusion (rows = expected, columns = predicted)")
    print("     " + " ".join(f"{l:>3}" for l in letters))
    for i, expected in enumerate(letters):
        row = [
            int(((hy == i) & (predictions == j)).sum())
            for j in range(len(letters))
        ]
        print(f"{expected:>3}  " + " ".join(f"{n:>3}" for n in row))

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "linear64_bilstm64_meanpool_v1",
            "letters": letters,
            "preprocessing": "shape_wrist_size_presence_v1",
            "sample_hz": SAMPLE_HZ,
            "seed": SEED,
            "epochs": EPOCHS,
            "training_files": [c["name"] for c in train],
            "held_out_files": [c["name"] for c in held_out],
        },
        MODEL_PATH,
    )
    print(f"\nSaved {MODEL_PATH.name}")
    print(
        "Note: one signer, small dataset. The held-out clips come from the "
        "same person and setup, so this does not show other-signer accuracy."
    )


if __name__ == "__main__":
    main()
