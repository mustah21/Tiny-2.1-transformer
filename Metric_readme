# Tiny-2.1 Transformer Homework

A small character-level Transformer trained on a custom Q&A dataset about Transformers and machine learning.

## Dataset

The dataset contains 57 Q&A groups with different question phrasings and answer alternatives.

Examples of topics:

- What is a Transformer?
- What is self-attention?
- What is multi-head attention?
- What is positional encoding?
- What is an embedding?
- What is fine-tuning?
- What is RAG?
- What is knowledge distillation?

Each training example follows:

question + "\n" + answer + "\n"

The context length is limited to 128 characters.

## Model

Main configuration:

| Setting | Value |
|---|---:|
| Embedding dimension (D) | 64 |
| Transformer layers (L) | 3 |
| Attention heads (H) | 4 |
| MLP hidden dimension (HID) | 128 |
| Batch size | 32 |
| Parameters | 113,152 |

The model uses character-level tokenization, causal self-attention, RMSNorm, residual connections, and an MLP.

## PC Training

The model was trained locally using PyTorch for approximately 5 minutes.

Results:

| Metric | Result |
|---|---:|
| Training time | ~300 seconds |
| Steps | 4,579 |
| Steps/sec | ~15.3 |
| Final loss | ~0.001 |
| Parameters | 113,152 |

The loss decreased from 3.360 at step 100 to approximately 0.001.

## Testing

A known question worked well:

```text
Q: What is a Transformer?
A: A Transformer is a neural network architecture based mainly on attention.
