# AIROST — ASL Recognition

This project contains a working single-letter recogniser and word
builder, plus an experimental video-to-letter-sequence model.

## Environment

Developed on Windows using Python 3.13.17.

## Setup

Open a terminal in the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Required files in the project root:

- hand_landmarker.task
- asl_static_u_updated_600_model.pt
- asl_sequence_pilot.pt

## Run the working applications

Single-letter recognition:

```powershell
python .\live_u_updated_600.py
```

Word builder:

```powershell
python .\live_words.py
```

Word builder controls:
- Hold a confident letter steady to add it.
- Lower the hand briefly before repeating the same letter.
- Space: add a space.
- Backspace: delete.
- C: clear.
- P: pause/resume.
- 1–3: select an autocomplete suggestion.
- Q: quit.

Click inside the camera window before using keyboard controls.

## Experimental sequence model

Architecture: bidirectional LSTM trained with CTC loss.

The model takes a sequence of hand landmarks and predicts letters.
CTC beam search decodes the predictions without restricting them
to a fixed word dictionary.

Training data:
- CAT: 5 clips
- DOG: 5 clips
- HELLO: 9 clips
- BOOK: 7 clips
- THANKS: 5 clips
- Total: 31 clips, recorded by Jan

Results on these training recordings:
- Greedy decoding: 0/31 words exactly correct
- Beam search: 27/31 words exactly correct

These are training results, not independent test accuracy.

## Sequence pipeline files

- record_asl_sequences.py — records training videos and JSON metadata
- extract_asl_sequences.py — extracts landmark sequences
- train_asl_sequence.py — trains the experimental model
- ctc_beam_decoder.py — CTC prefix beam search
- check_sequence_decoder.py — checks decoding on training recordings
- record_asl_test.py — records separate test videos

The recorder controls are:
- R: start a 3-second countdown, then record
- Space: stop and save
- Q: quit; also saves an active recording

## Current next task

1. Record two fresh clips each of CAT, DOG, HELLO, BOOK and THANKS
   using record_asl_test.py.
2. Keep these in sequence_test_videos.
3. Extract test landmarks into a separate sequence_test_landmarks folder.
4. Evaluate using the saved asl_sequence_pilot.pt and beam search.
5. Report exact-word accuracy and the predicted spellings.

The test extraction and evaluation scripts still need to be prepared.
Do not retrain on the test clips before evaluating.

## Data transfer

Large datasets, webcam photos, videos, extracted landmarks and CSV
files are excluded from GitHub.

For continuing sequence training, obtain these folders separately:
- sequence_videos
- sequence_landmarks

Keep each video's JSON metadata beside its AVI file.
Preserve the signer/session/word folder structure.

Reproducing the static letter training additionally requires its
CSV datasets, including:
- landmarks_static.csv
- landmarks_extra_mns_2x_u_updated.csv

## Limitations and planned work

- The original letter model classifies individual frames; J/Z are handled by a separate motion model (live_combined.py).
- The sequence model is an early experiment with a few training words.
- Recognition of unfamiliar words and other signers is not established.
- Digits are handled by a separate gesture model (live_gesture.py).

Keep the working static model and word builder as the baseline.

## Quick start
Run `python .\menu.py` and choose a feature. The menu shows the command to run.

## Programs
- menu.py: start here. Choose a feature and it shows the command to run
- live_combined.py: still letters A-Z, press R then Space for J/Z motion
- live_words_jz.py: word builder with J/Z (R to start, R to stop)
- live_word_test.py: whole words (CAT, DOG, BOOK)
- live_gesture.py: digits 0-10

## Limits
- All recordings are from one signer, one hand and one camera setup.
- The word model only recognises the words it was trained on.
- Digits are the signer's own versions of the gestures.
- Held-out test sets are small, so accuracy figures are indicative only.