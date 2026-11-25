"""Train on a growing list of words, one word at a time.

1. Edit WORDS below (start with ["CAT"], then add the next word).
2. Run:  python .\\train_word_by_word.py

For each word, the last 2+ takes (about 20%) are held out and never
trained on. They are the test. Saves asl_word_model.pt only (your other
checkpoints are not touched).
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ctc_beam_decoder import beam_decode
from train_asl_sequence import LETTERS, TO_INDEX, SequenceModel

# ---- EDIT THIS LINE: add one word at a time ------------------------------
WORDS = ["CAT", "DOG", "BOOK","HELLO","THANKS"] 
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sequence_landmarks"
MODEL_PATH = ROOT / "asl_word_model.pt"

EPOCHS = 1500
SAMPLE_HZ = 15
BEAM_SIZE = 25
SEED = 42

torch.manual_seed(SEED)
torch.set_num_threads(2)


def load_clips():
    clips = []
    for path in sorted(DATA.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            label = str(data["label"].item())
            if label not in WORDS:
                continue
            if str(data["preprocessing"].item()) != "shape_wrist_size_presence_v1":
                raise ValueError(f"Unexpected preprocessing: {path}")
            features = data["features"].astype(np.float32)
            times = data["timestamps"].astype(np.float64)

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
        repeats = sum(a == b for a, b in zip(label, label[1:]))
        if len(indices) < len(label) + repeats:
            raise ValueError(f"Clip too short for its label: {path}")

        clips.append(
            {
                "name": str(path.relative_to(DATA)),
                "label": label,
                "x": torch.from_numpy(np.ascontiguousarray(features[indices])),
            }
        )
    return clips


def main():
    clips = load_clips()

    train, held_out = [], []
    print("Clips found:", {w: sum(c["label"] == w for c in clips) for w in WORDS})

    for word in WORDS:
        group = sorted((c for c in clips if c["label"] == word), key=lambda c: (Path(c["name"]).parts[1], c["name"]))
        if len(group) < 5:
            raise RuntimeError(
                f"{word} has only {len(group)} clips. Record at least 5 "
                "(10 is better, in two separate recorder runs)."
            )
        count = max(2, round(len(group) * 0.2))
        train.extend(group[:-count])
        held_out.extend(group[-count:])

    print(f"Training on {len(train)} clips, testing on {len(held_out)} held-out clips.")

    x = pad_sequence([c["x"] for c in train], batch_first=True)
    lengths = torch.tensor([len(c["x"]) for c in train])
    targets = torch.tensor([TO_INDEX[ch] for c in train for ch in c["label"]])
    target_lengths = torch.tensor([len(c["label"]) for c in train])

    model = SequenceModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        log_probs = model(x, lengths).log_softmax(dim=-1).transpose(0, 1)
        loss = criterion(log_probs, targets, lengths, target_lengths)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if epoch == 1 or epoch % 100 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS} | loss {loss.item():.3f}", flush=True)

    model.eval()
    results = {w: [0, 0] for w in WORDS}

    print("\nHeld-out takes (never trained on)")
    print("-" * 56)
    with torch.inference_mode():
        for clip in held_out:
            inputs = clip["x"].unsqueeze(0)
            scores = model(inputs, torch.tensor([len(clip["x"])]))
            guess = beam_decode(
                scores.log_softmax(dim=-1)[0].numpy(), LETTERS, beam_size=BEAM_SIZE
            )
            ok = guess == clip["label"]
            results[clip["label"]][0] += int(ok)
            results[clip["label"]][1] += 1
            print(f"{'OK   ' if ok else 'WRONG'} expected {clip['label']} | got {guess or '(blank)'}")

    print("\nPer word:", {w: f"{a}/{b}" for w, (a, b) in results.items()})
    all_ok = all(a == b for a, b in results.values())
    if all_ok:
        print("\nPASS - every held-out take is correct. Add the next word to WORDS.")
    else:
        bad = [w for w, (a, b) in results.items() if a < b]
        print(f"\nNOT YET - record 5 more takes of: {', '.join(bad)}, then extract and retrain.")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "linear64_bilstm64_ctc_v1",
            "letters": LETTERS,
            "blank_index": 0,
            "preprocessing": "shape_wrist_size_presence_v1",
            "sample_hz": SAMPLE_HZ,
            "words": WORDS,
            "training_files": [c["name"] for c in train],
        },
        MODEL_PATH,
    )
    print(f"Saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
