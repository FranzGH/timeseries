# Lab 6A — Learning where to look in a temporal sequence

## Materials
- `lab06a_attention_student.ipynb`: runnable guided notebook, with questions and small parameter-change exercises.
- `lab06a_attention_teacher_executed.ipynb`: same code, complete answers and executed outputs.
- `lab06a_attention_intro_slides.pptx`: 10 editable introductory slides.

## Setup
Use a fresh Python 3 Jupyter kernel. Install dependencies if needed:

```bash
pip install numpy matplotlib 'keras>=3' torch jupyter
```

Restart the kernel, then run cells in order. The notebook sets `KERAS_BACKEND=torch` before importing Keras. No TensorFlow, GPU or external data is required. In a notebook where Keras was already imported using a different backend, restart before running. The instructor edition was tested on CPU with Keras 3.13.2 and PyTorch 2.10.0. Training took approximately 12 seconds on the test machine; other machines may vary.

## Teaching plan (120 min)
| Section | Duration | Main objective |
|---|---:|---|
| 1 | 15 min | Change query and observe soft retrieval |
| 2 | 20 min | Calculate Q/K/V, tensor shapes and scaling |
| 3 | 15 min | Interpret attention heatmaps |
| 4 | 20 min | Permutation equivariance and positional information |
| 5 | 15 min | Causality via future-input perturbation |
| 6 | 35 min | Train and compare models; inspect learned weights |

Scope is Lecture 6, slides 1–92. Multi-head attention, full Transformer blocks and patching are intentionally excluded. Start with the slide presentation, then have students work through the notebook. Ask them to predict the result before changing any parameter. Distribute only the student notebook initially. The teacher notebook includes the same executable code and explanatory answers; no difficult programming is required.

## Results from the reference run (instructor only)
On 1,200 independent test samples, test MAE was 0.6518 (fixed lag), 0.4705 (uniform mean), 0.4740 (SimpleRNN), 0.0183 (single-head attention) and 0 (rule-based oracle). The largest final-query attention weight pointed to the correct record in 100% of these test samples. The mean weight on the correct record was 0.660. The oracle is an exact engineered rule, not a learned model. The two neural models have 229 and 201 parameters, respectively. Training used validation-based selection, one seed and a common epoch budget. Do not generalize this result to industrial forecasting, gated RNNs or longer sequences. Results may vary with software, seed or changed hyperparameters.

## Suggested assessment
Check conceptual answers, interpretation of the heatmaps and causal test, model comparison, and the final query-switching experiment. The optional extension can investigate a GRU or new lookback length with fresh splits. The key educational outcome is to distinguish fixed model parameters from dynamically computed attention weights.
