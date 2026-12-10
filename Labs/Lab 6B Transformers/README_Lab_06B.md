# Lab 6B — From self-attention to patch-based forecasting

Lecture 6, slides 93–187. Suggested duration: two hours.

## Files
- `lab06b_transformer_student.ipynb`: runnable guided activities, parameter experiments, nine interpretation questions.
- `lab06b_transformer_teacher_executed.ipynb`: same code, complete answers and executed outputs.

## Setup
Python 3.10+ and a fresh notebook kernel. Install `numpy matplotlib scikit-learn keras torch jupyter` with pip (Keras 3 required). Run all cells in order. The first cell selects the Keras PyTorch backend. No GPU or external data required.

## Instructor notes
The main experiment uses 96 historical values and 12 forecast horizons. Compare persistence, seasonal-24, Ridge, raw-token Transformer and a small PatchTST-inspired model. Raw and patch models have different parameter counts, despite sharing encoder dimensions and training budgets. The optional overlapping-patch experiment is validation-only and disabled by default.

Reference test MAE: persistence 0.8541, seasonal-24 0.4406, Ridge 0.0709, raw Transformer 0.1301, patch Transformer 0.1982. The patch model uses 144 attention scores per head, versus 9,216 for raw attention (64-fold reduction). Training times are environment-dependent. Synthetic results do not establish superiority on real industrial data.

The final activity demonstrates channel independence and a hand-coded backcast/residual/forecast analogy, then asks students to choose candidate architectures for task-specific and low-data settings. It does not train full N-BEATS, InceptionTime, MiniROCKET or pretrained forecasting models.
