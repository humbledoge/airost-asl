from pathlib import Path
import copy
import csv

import numpy as np
import torch
from torch import nn

from model_utils import LETTERS, build_model, prepare_coordinates


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "landmarks_static.csv"
MODEL_FILE = ROOT / "asl_static_mn_ablation_model.pt"

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space"]

SEED = 42
EPOCHS = 200

torch.manual_seed(SEED)
torch.set_num_threads(2)
rng = np.random.default_rng(SEED)

# ---------- Load the labelled coordinates ----------

features = []
targets = []
sources = []

with DATA_FILE.open(newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        label = row["label"]

        if label not in LETTERS:
            continue

        coordinates = [
            float(row[f"{axis}{point}"])
            for point in range(21)
            for axis in ("x", "y", "z")
        ]

        # The Kaggle images are square: height / width = 1.
        features.append(prepare_coordinates(coordinates))
        targets.append(LETTERS.index(label))
        sources.append(row["source_image"])

if not features:
    raise RuntimeError("No usable examples found in the CSV.")

X = torch.from_numpy(np.stack(features))
y = torch.tensor(targets, dtype=torch.long)

# ---------- Split each letter into training and validation ----------
# This is an exploratory random split, not a final independent test.

train_indices = []
validation_indices = []

for class_id, letter in enumerate(LETTERS):
    indices = np.flatnonzero(np.asarray(targets) == class_id)
    rng.shuffle(indices)

    if len(indices) < 5:
        raise RuntimeError(f"Too few examples for {letter}.")

    validation_count = max(1, round(len(indices) * 0.2))

    validation_indices.extend(indices[:validation_count].tolist())
    train_indices.extend(indices[validation_count:].tolist())

train_indices = torch.tensor(train_indices, dtype=torch.long)
validation_indices = torch.tensor(validation_indices, dtype=torch.long)

X_train = X[train_indices]
y_train = y[train_indices]

keep = (y_train != LETTERS.index("M")) & (y_train != LETTERS.index("N"))
X_train = X_train[keep]
y_train = y_train[keep]

webcam_features = []
webcam_targets = []

with (ROOT / "landmarks_extra_mn_ablation.csv").open(
    newline="", encoding="utf-8"
) as file:
    for row in csv.DictReader(file):
        coordinates = [
            float(row[f"{axis}{point}"])
            for point in range(21)
            for axis in ("x", "y", "z")
        ]
        webcam_features.append(prepare_coordinates(coordinates))
        webcam_targets.append(LETTERS.index(row["label"]))

if not webcam_features:
    raise RuntimeError("Run extract_webcam_train.py first.")

X_train = torch.cat([X_train, torch.from_numpy(np.stack(webcam_features))])
y_train = torch.cat([y_train, torch.tensor(webcam_targets, dtype=torch.long)])

print(f"Added {len(webcam_features)} webcam training examples.")
X_validation = X[validation_indices]
y_validation = y[validation_indices]

# Save which source pictures went into each set.
validation_set = set(validation_indices.tolist())

with (ROOT / "static_mendeley_split.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(["source_image", "label", "split"])

    for index, source in enumerate(sources):
        split = "validation" if index in validation_set else "train"
        writer.writerow([source, LETTERS[targets[index]], split])

print(f"Training examples: {len(X_train)}")
print(f"Validation examples: {len(X_validation)}")
print(f"Letters: {LETTERS}")
print("\nStarting training...", flush=True)

# ---------- Define our model and learning method ----------

model = build_model(len(LETTERS))
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001,
)

best_validation_loss = float("inf")
best_weights = None
best_epoch = 0

# ---------- Train ----------

for epoch in range(1, EPOCHS + 1):
    model.train()

    optimizer.zero_grad()
    scores = model(X_train)
    loss = loss_function(scores, y_train)
    loss.backward()
    optimizer.step()

    # Evaluate without updating weights.
    model.eval()

    with torch.no_grad():
        validation_scores = model(X_validation)
        validation_loss = loss_function(
            validation_scores, y_validation
        ).item()

        predictions = validation_scores.argmax(dim=1)
        validation_accuracy = (
            predictions == y_validation
        ).float().mean().item()

    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        best_weights = copy.deepcopy(model.state_dict())
        best_epoch = epoch

    if epoch == 1 or epoch % 25 == 0:
        print(
            f"Epoch {epoch:3d}/{EPOCHS} | "
            f"Training loss: {loss.item():.4f} | "
            f"Validation accuracy: {validation_accuracy:.1%}",
            flush=True,
        )

# ---------- Restore and save the best model ----------

model.load_state_dict(best_weights)
model.eval()

torch.save(
    {
        "state_dict": model.state_dict(),
        "letters": LETTERS,
        "preprocessing": "wrist_relative_max_distance_v1",
        "seed": SEED,
        "best_epoch": best_epoch,
    },
    MODEL_FILE,
)

with torch.no_grad():
    predictions = model(X_validation).argmax(dim=1)
    accuracy = (
        predictions == y_validation
    ).float().mean().item()

    print(f"\nBest model came from epoch {best_epoch}")
    print(f"Pilot validation accuracy: {accuracy:.1%}")

    for class_id, letter in enumerate(LETTERS):
        mask = y_validation == class_id
        correct = (predictions[mask] == class_id).sum().item()
        total = mask.sum().item()
        print(f"{letter}: {correct}/{total} correct")

print(f"\nModel saved to: {MODEL_FILE}")
print("Training complete!")