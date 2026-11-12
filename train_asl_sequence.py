from pathlib import Path
import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.nn.utils.rnn import pad_packed_sequence


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sequence_landmarks"
MODEL_PATH = ROOT / "asl_sequence_pilot.pt"

SEED = 42
EPOCHS = 1000
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# Index 0 is CTC's blank symbol.
TO_INDEX = {letter: i + 1 for i, letter in enumerate(LETTERS)}

torch.manual_seed(SEED)
torch.set_num_threads(2)


class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(67, 64),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.output = nn.Linear(128, 27)

    def forward(self, x, lengths):
        x = self.encoder(x)
        packed = pack_padded_sequence(
            x, lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed, batch_first=True)
        return self.output(x)


def decode(scores, lengths):
    predictions = scores.argmax(dim=-1)
    words = []

    for row, length in zip(predictions, lengths):
        previous = None
        characters = []

        for index in row[:int(length)].tolist():
            if index != 0 and index != previous:
                characters.append(LETTERS[index - 1])
            previous = index

        words.append("".join(characters))

    return words


def main():
    sequences = []
    labels = []
    source_files = []

    for path in sorted(DATA.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            version = str(data["preprocessing"].item())
            if version != "shape_wrist_size_presence_v1":
                raise ValueError(f"Unexpected preprocessing: {path}")

            features = data["features"].astype(np.float32)
            label = str(data["label"].item())
            timestamps = data["timestamps"].astype(np.float64)

        if (
            features.ndim != 2
            or features.shape[1] != 67
            or not np.isfinite(features).all()
        ):
            raise ValueError(f"Invalid features: {path}")

        if not label or any(char not in TO_INDEX for char in label):
            raise ValueError(f"Invalid label: {path}")

        if (
            len(timestamps) != len(features)
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
        ):
            raise ValueError(f"Invalid timestamps: {path}")

        # Sample approximately 15 frames per second using capture timestamps.
        # Nearest-frame sampling preserves the hand-presence flag.
        grid = np.arange(timestamps[0], timestamps[-1] + 1e-8, 1 / 15)
        right = np.searchsorted(timestamps, grid)
        right = np.clip(right, 0, len(timestamps) - 1)
        left = np.maximum(right - 1, 0)
        indices = np.where(
            np.abs(timestamps[left] - grid)
            <= np.abs(timestamps[right] - grid),
            left, right,
        )
        features = features[indices]

        # Repeated letters require additional CTC time steps.
        repeats = sum(a == b for a, b in zip(label, label[1:]))
        if len(features) < len(label) + repeats:
            raise ValueError(f"Clip too short for its label: {path}")

        sequences.append(torch.from_numpy(features))
        labels.append(label)
        source_files.append(str(path.relative_to(DATA)))

    if not sequences:
        raise RuntimeError("No extracted sequences found.")

    x = pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)

    targets = torch.tensor(
        [TO_INDEX[char] for word in labels for char in word],
        dtype=torch.long,
    )
    target_lengths = torch.tensor(
        [len(word) for word in labels], dtype=torch.long
    )

    model = SequenceModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)

    best_loss = float("inf")
    best_weights = None
    best_epoch = 0

    print(f"Loaded {len(sequences)} training clips.")
    print("Pipeline experiment: no independent test set yet.", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        scores = model(x, lengths)
        log_probs = scores.log_softmax(dim=-1).transpose(0, 1)
        loss = criterion(log_probs, targets, lengths, target_lengths)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite CTC loss; inspect the sequences.")

        # Keep the weights that produced this loss.
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        if epoch == 1 or epoch % 25 == 0:
            guesses = decode(scores.detach(), lengths)
            correct = sum(a == b for a, b in zip(guesses, labels))
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | "
                f"CTC loss: {loss.item():.4f} | "
                f"Training words correct: {correct}/{len(labels)}",
                flush=True,
            )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

    model.load_state_dict(best_weights)
    model.eval()

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "linear64_bilstm64_ctc_v1",
            "letters": LETTERS,
            "blank_index": 0,
            "preprocessing": "shape_wrist_size_presence_v1",
            "sample_hz": 15,
            "seed": SEED,
            "best_epoch": best_epoch,
            "training_files": source_files,
        },
        MODEL_PATH,
    )

    with torch.inference_mode():
        guesses = decode(model(x, lengths), lengths)

    print("\nPredictions on TRAINING recordings:")
    for source, expected, predicted in zip(source_files, labels, guesses):
        print(f"{source}: {expected} -> {predicted or '(blank)'}")

    print(f"\nSaved: {MODEL_PATH}")
    print("Next: evaluate on fresh recordings not used for training.")


if __name__ == "__main__":
    main()