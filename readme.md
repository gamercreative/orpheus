# Orpheus — LSTM-based handwriting generation

Orpheus is a PyTorch sequence model that generates letter strokes. It uses an LSTM to learn pen trajectories and supports variable-length sequences, GPU training, and stroke visualisation. The dataset was recorded, curated, and cleaned by the author.

This was my first end-to-end implementation of a model from scratch. The project is experimental, and its README documents both what worked and what I learned while building it.

## Features

- Trains on variable-length sequences using padding.
- Covers lowercase letters a–z.
- Uses GPU acceleration when available.
- Visualises generated stroke sequences.

## Architecture

- **Input:** `[dx, dy, pen_state, timestamp]` sequence.
- **Model:** LSTM sequence model with embeddings for letter identity.
- **Output:** Predicted stroke values and pen states, including start and stop tokens.
- **Losses:** Mean squared error for `dx` and `dy`; cross-entropy for pen states.

## Dataset

Stroke samples were captured with a Python/Pygame tool, then cleaned and visualised with Julia before being saved as JSON. The dataset contains handwriting samples collected for this project.

## Training and inference

Training uses an autoregressive approach augmented with scheduled teacher forcing. The model learns stroke coordinates, pen states, and sequence start and end tokens. Inference generates strokes autoregressively.

## What I learned

- How to combine Julia-based data preparation with a PyTorch training pipeline.
- How sequence structure and pen-state prediction affect generated handwriting.
- How to debug a full model-training and inference workflow, not just its architecture.
