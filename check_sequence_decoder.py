from ctc_beam_decoder import beam_decode
from train_asl_sequence import LETTERS
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_asl_sequence import SequenceModel, decode, TO_INDEX


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)

checkpoint = torch.load(
    ROOT / "asl_sequence_pilot.pt",
    map_location="cpu",
    weights_only=True,
)
model = SequenceModel()
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# No length normalization: compare probabilities of complete strings.
criterion = nn.CTCLoss(blank=0, reduction="sum")
expected_wins = 0
total = 0
beam_correct = 0

for path in sorted((ROOT / "sequence_landmarks").rglob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        features = data["features"].astype(np.float32)
        times = data["timestamps"].astype(np.float64)
        expected = str(data["label"].item())

    # Exactly the same sampling as training.
    grid = np.arange(times[0], times[-1] + 1e-8, 1 / 15)
    right = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(
        np.abs(times[left] - grid) <= np.abs(times[right] - grid),
        left, right,
    )

    x = torch.from_numpy(features[indices]).unsqueeze(0)
    lengths = torch.tensor([x.shape[1]], dtype=torch.long)

    with torch.inference_mode():
        scores = model(x, lengths)
        predicted = decode(scores, lengths)[0]
        log_probs = scores.log_softmax(-1).transpose(0, 1)
        beam_prediction = beam_decode(
            log_probs[:, 0, :].cpu().numpy(),
            LETTERS,
            beam_size=25,
        )

        def sequence_loss(text):
            target = torch.tensor(
                [TO_INDEX[c] for c in text], dtype=torch.long
            )
            target_length = torch.tensor([len(text)], dtype=torch.long)
            return criterion(
                log_probs, target, lengths, target_length
            ).item()

        expected_loss = sequence_loss(expected)
        greedy_loss = sequence_loss(predicted)

    expected_wins += int(expected_loss < greedy_loss)
    total += 1
    beam_correct += int(beam_prediction == expected)
    print(f"Expected: {expected} | Beam: {beam_prediction or '(blank)'}")

    print(
        f"{expected} -> {predicted or '(blank)'} | "
        f"Expected loss: {expected_loss:.3f} | "
        f"Greedy loss: {greedy_loss:.3f}"
    )

print(
    f"\nExpected spelling has higher probability than greedy output: "
    f"{expected_wins}/{total}"
)
print("Lower loss means higher complete-sequence probability.")
print(f"Beam search training words correct: {beam_correct}/{total}")