# ScanReady
A practice prototype commissioned by Adithyan Arun and implemented by his AI assistant. It is not a claim of candidate-authored work and was not submitted as a hiring assessment.

## What it does
A local browser tool checks class-note photos for blur and low contrast. It gives a retake suggestion or asks you to check manually when its class scores are close. Photos are never uploaded. It is not OCR or a general image quality detector.

## Run it
```sh
python -m http.server 8000 --directory dist
```
Open http://127.0.0.1:8000. Use the three labeled synthetic examples or upload your own non-sensitive photo. The shipped model is already trained. Rebuild on Linux with `pip install -r requirements.txt` and `python train.py` (DejaVu and Liberation fonts required). Run `node verify.cjs` for an inference parity check.

## Model and results
Two hidden layers (48 and 24 ReLU units) learn from 128 local contrast and edge features. Training uses 1,500 balanced generated images; evaluation uses 450 new images and font families not seen during training. Balanced accuracy: **98.7% synthetic**, versus **94.9% synthetic** for a simple logistic baseline on global aggregates. Class order: ready, blurry, low contrast. Row = true label, column = prediction.
```
147   3   0
  3 147   0
  0   0 150
```
These are synthetic-only results; handwriting, actual phone photos, mixed defects and non-document images are not validated. Scores are not calibrated probabilities. The three bundled examples are illustrative and were selected from correctly predicted held-out images. A simple baseline already does well, so the neural network is not yet justified for production.

## Make it your own
Photograph ten pages of your notes both sharp and blurred, and label them before running the checker. Record specific misses. Compare the simple baseline against the network on your real notes before spending time on a bigger architecture. If you use this for anything evaluated, check the rules and disclose the starter and any AI help.

## Demo
The `demo/` folder contains a captioned walkthrough with a Kokoro (Michael) synthetic voice and explicit project credits. It is a practice demo, not a hiring submission.
