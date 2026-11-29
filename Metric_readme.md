# Tiny-2.1 Transformer

A small character-level Transformer trained on a custom Q&A dataset about Transformers and machine learning. The model was trained on a PC with PyTorch (CPU), ported to Keras and trained on a Colab T4 GPU, and then used for a set of architecture and hyperparameter experiments.

Original model: [Tiny-2.1](https://github.com/WollyMonjac/Tiny-2.1). My fork: https://github.com/mustah21/Tiny-2.1-transformer

> Items marked **TODO** are numbers or text I still need to fill in.

---

## Dataset

The dataset contains 57 Q&A groups, each with several question phrasings and answer alternatives. This expands to **390 training pairs** (`len(my_data.PAIRS) == 390` in the Colab notebook).

Example topics:

- What is a Transformer?
- What is self-attention?
- What is multi-head attention?
- What is positional encoding?
- What is an embedding?
- What is fine-tuning?
- What is RAG?
- What is knowledge distillation?

Each training example is `question + "\n" + answer + "\n"`.

Constraints from Tiny-2.1:

- Character-level tokenization, `VOCAB = 97`: printable ASCII (codes 32..126) plus `\n`.
- Each example is at most `CTX = 128` characters.

---

## Model

Main configuration (used for the PC and first Colab runs):

| Setting | Value |
|---|---:|
| Embedding dimension (D) | 64 |
| Transformer layers (L) | 3 |
| Attention heads (H) | 4 |
| MLP hidden dimension (HID) | 128 |
| Batch size | 32 |
| Parameters | 113,152 |
| float32 size | ~442 KB |
| 8-bit size (approx., 1 byte per weight) | ~110 KB |

Architecture: token + position embeddings, `L` pre-norm blocks (RMSNorm, causal multi-head attention with bias-free Q/K/V/O projections, ReLU MLP, residual connections), a final RMSNorm, and weight-tied output logits (`norm(x) @ emb^T`).

Sanity check for the Keras port: the configuration `D=96, L=4, H=4, HID=256` has **366,528 parameters**, which matches the ~367K parameters of the original Tiny-2.1.

---

## PC Training (PyTorch, CPU)

The model was trained locally with PyTorch on the laptop CPU.

| Metric | Result |
|---|---:|
| Training time | ~300 seconds (5 min) |
| Steps | 4,579 |
| Steps/sec | ~15.3 |
| Final loss | ~0.001 |
| Parameters | 113,152 |

The loss decreased from 3.360 at step 100 to about 0.001.

---

## Colab GPU Training (Keras / TensorFlow)

The training pipeline was ported to Keras and run on a Colab **T4 GPU** (TensorFlow 2.21, Keras 3.13.2).

Port details:

- `RMSNorm`, `Block` (causal attention + ReLU MLP), and `TinyTransformer` (weight-tied output) reimplemented with `keras.layers`.
- Masked next-token cross-entropy loss (padding is masked out).
- `AdamW` (lr 2e-3, weight decay 0.01) with `global_clipnorm=1.0`.
- The training step is compiled with `@tf.function(input_signature=[(None, None) int32, (None, None) int32, (None, None) float32])`, so TensorFlow traces the graph **once** even though every batch is padded to a different length `T`.

PC CPU vs. Colab GPU:

| Setup | Config | Steps/sec | Loss |
|---|---|---:|---:|
| PC CPU (PyTorch) | D=64, L=3, H=4, HID=128, bs=32 | ~15.3 | ~0.001 |
| Colab T4 (Keras), same config | D=64, L=3, H=4, HID=128, bs=32 | **TODO** | **TODO** |
| Colab T4 (Keras), closest Part 4 run | D=64, **L=4**, H=4, HID=128, bs=32 | 55.3 | 0.111 (eval) |

The closest Part 4 run uses 4 layers, not 3, so it is not a like-for-like comparison with the PC run. It still suggests a speedup of roughly 3.6x or more for a slightly larger model. **TODO:** add the Colab steps/sec and loss for the exact `L=3` configuration.

Lesson from porting: **TODO** (one sentence, for example the retracing issue with variable sequence length).

---

## Part 4: Architecture and Hyperparameter Experiments

Each configuration was trained from scratch for **3 minutes** on the Colab T4 with the same seed (0) and the same time budget. Because the budget is in time, not steps, larger models complete fewer optimizer steps.

Settings common to all runs: lr 2e-3, AdamW with weight decay 0.01 (RMSNorm gains excluded), gradient clipping 1.0, batch size 32 unless noted.

Metrics:

- **Train loss**: mean of the last 20 logged training losses (logged every 10 steps).
- **Eval loss**: masked cross-entropy over all 390 pairs. This measures how well the model fits the training data, not generalization to new phrasings.
- **8-bit size** is approximate (about 1 byte per weight, without quantization scales).

### 1. Depth (D=96, H=4, HID=256 fixed)

| L | Params | float32 KB | 8-bit KB | Steps | Steps/s | Tokens/s | Train loss | Eval loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 107,904 | 421.5 | 105.4 | 21,257 | 118.1 | 407,668 | 0.1308 | 0.1620 |
| 4 | 366,528 | 1,431.8 | 357.9 | 8,552 | 47.5 | 163,962 | 0.0499 | 0.0502 |
| 6 | 538,944 | 2,105.2 | 526.3 | 5,982 | 33.2 | 114,667 | 0.0517 | 0.0509 |

### 2. Width and MLP capacity (L=4, H=4 fixed)

| D / HID | Params | float32 KB | 8-bit KB | Steps | Steps/s | Tokens/s | Train loss | Eval loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 / 128 | 146,048 | 570.5 | 142.6 | 9,954 | 55.3 | 190,869 | 0.1154 | 0.1111 |
| 96 / 256 | 366,528 | 1,431.8 | 357.9 | 8,552 | 47.5 | 163,962 | 0.0499 | 0.0502 |
| 128 / 384 | 685,312 | 2,677.0 | 669.2 | 7,602 | 42.2 | 145,724 | 0.0529 | 0.1081 |

The `128 / 384` row has an eval loss about twice its train loss. The eval set is the training data, so this is unlikely to be overfitting. It most likely reflects a loss spike in the final steps with the constant learning rate, so this single run should not be read as "wider is worse". See Limitations.

### 3. Attention heads (D=96, L=4, HID=256 fixed)

| H | Head dim | Params | Steps | Steps/s | Tokens/s | Train loss | Eval loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 96 | 366,528 | 10,395 | 57.7 | 199,323 | 0.0511 | 0.0506 |
| 4 | 24 | 366,528 | 8,552 | 47.5 | 163,962 | 0.0499 | 0.0502 |
| 8 | 12 | 366,528 | 6,980 | 38.8 | 133,820 | 0.0511 | 0.0516 |

The parameter count is identical for all head counts, because heads split `D` and do not add parameters.

### 4. Batch size (D=96, L=4, H=4, HID=256, same lr)

| bs | Steps | Steps/s | Tokens/s | Train loss | Eval loss |
|---:|---:|---:|---:|---:|---:|
| 32 | 8,552 | 47.5 | 163,962 | 0.0499 | 0.0502 |
| 256 | 1,393 | 7.7 | 213,621 | 0.0788 | 0.0720 |

---

## Analysis

**Depth.** One block is clearly insufficient: it reaches an eval loss of 0.162 compared with 0.050 for four blocks. Going from 4 to 6 blocks gave no measurable gain (0.0502 vs 0.0509, within what I would expect from run-to-run noise) while costing 47% more parameters and about 30% lower throughput (47.5 vs 33.2 steps/s). In a fixed 3-minute budget, extra depth mainly means fewer optimizer steps.

**Width.** The smallest configuration (D=64, HID=128, 146K parameters) is clearly worse (eval 0.111) than D=96, HID=256 (eval 0.050). Parameters grow about 2.5x from the smallest to the middle configuration and about 1.9x from the middle to the widest. The widest configuration reached a similar train loss (0.0529) as the middle one, so I see no evidence that extra width helps on this dataset, but its eval loss (0.108) is inconsistent with its train loss and needs a repeat run before drawing a conclusion.

**Heads.** With the parameter count fixed, H=1, 4, and 8 reach statistically indistinguishable losses (0.0506, 0.0502, 0.0516), while speed drops as heads increase (57.7, 47.5, 38.8 steps/s). H=1 is about 21% faster than H=4 at the same loss. On this small, repetitive dataset, multiple heads do not show a measurable benefit.

**Batch size.** At the same wall-clock time, `bs=256` completed 6x fewer steps (1,393 vs 8,552) and ended with a higher loss (0.072 vs 0.050). Token throughput rose only 1.3x (164K to 214K tokens/s), so per-step cost grows almost linearly with batch size. I kept the learning rate at 2e-3 for both runs, so the effect of batch size is confounded with the learning rate. I did not time data generation separately, so I cannot say whether Python batch creation was the bottleneck.

**Best tradeoff.** `D=96, L=4, HID=256` (366K parameters, about 358 KB in 8 bits) reaches the lowest eval loss (about 0.050) in the 3-minute budget. Deeper (L=6) and wider (D=128) models cost more parameters and compute without a clear gain. The 146K-parameter configuration is a reasonable choice when size and speed matter more than loss. Within the best configuration, H=1 is slightly faster at the same loss, but a single seed on a small dataset is not enough to recommend it in general.

---

## Testing

A known question worked well:

```text
Q: What is a Transformer?
A: A Transformer is a neural network architecture based mainly on attention.
```

**TODO:** add 4 to 6 test prompts with the model's actual output, covering an exact match, an unseen paraphrase, and at least one failure or hallucination.

---

## How to Run

**PC (PyTorch, CPU):**

```bash
git clone https://github.com/mustah21/Tiny-2.1-transformer
cd Tiny-2.1-transformer/training
python3 train_hw.py 5 my_pc_model.pt
```

**Colab (Keras, GPU):**

1. Open `tiny.ipynb` in Google Colab and set `Runtime -> Change runtime type -> T4 GPU`.
2. Run the cells in order: clone the repo, import `my_data`, define the model, and train.
3. Run the Part 4 cell to repeat the configuration experiments. It trains each configuration for 3 minutes (about 25 minutes in total).

---

## Files

- `my_data.py`: custom Q&A dataset
- `train_hw.py`: PC (PyTorch) training script
- `tiny.ipynb`: Colab Keras notebook, including the Part 4 experiments
- **TODO:** `my_pc_model.pt`, `my_pc_tiny.bin`, Keras weights (`my_keras_model.weights.h5`), and exported 8-bit `.bin`, with file sizes

---

## Limitations

- All eval losses are measured on the **training pairs**. They show how well the model fits the data, not how well it handles unseen phrasings. **TODO:** add a held-out paraphrase test.
- Each Part 4 configuration was run **once with one seed**. Differences smaller than about 0.005 in loss should be treated as noise, and the `D=128` row should be rerun.
- Fixed time budget: larger models completed fewer steps, so results mix model capacity with training length.
- The learning rate was constant (2e-3) with no warm-up or decay, which may cause loss spikes at the end of a run.
- The Part 3 notebook training cell applied weight decay to all parameters. The Part 4 runs exclude the 1D RMSNorm gains, as in the original design.
- The 8-bit sizes are estimates (1 byte per weight), not measured from an exported file.

---

## AI Assistant Reflection

**TODO:** write 3 to 5 sentences in your own words: which LLM(s) you used, one way it sped up your work, and one error or limitation you had to catch and fix yourself.
