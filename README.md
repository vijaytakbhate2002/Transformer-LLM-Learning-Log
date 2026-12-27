# Transformer & LLM Learning Log

A practical, block-wise learning journal documenting my understanding of Transformer architecture, Large Language Models (LLMs), their underlying mathematics, and hands-on implementations using Python and PyTorch.

The goal is to understand how Transformers work from the ground up—not simply memorize architecture diagrams or definitions.

## Learning Approach

- Learn one Transformer block at a time.
- Understand the **why**, **how**, and mathematical intuition behind each concept.
- Use small numerical examples to make tensor operations concrete.
- Implement concepts using Python and PyTorch.
- Connect every block to the overall Transformer architecture.
- Maintain practical implementations and interview-focused revision notes.

---

# Transformer Architecture — Learning Roadmap

| Block | Component | Status |
|---|---|---|
| 01 | Tokenization & Vocabulary | Completed |
| 02 | Input Embeddings | Completed |
| 03 | Positional Encoding | Pending |
| 04 | Self-Attention | Pending |
| 05 | Query, Key & Value Matrices | Pending |
| 06 | Scaled Dot-Product Attention | Pending |
| 07 | Multi-Head Attention | Pending |
| 08 | Feed-Forward Neural Network | Pending |
| 09 | Residual Connections & Layer Normalization | Pending |
| 10 | Encoder & Decoder Architecture | Pending |
| 11 | Masked Self-Attention & Cross-Attention | Pending |
| 12 | Training, Loss Functions & Optimization | Pending |
| 13 | Text Generation & Inference | Pending |
| 14 | LLM Fine-Tuning & Adaptation | Pending |

---

# Daily Learning Log

## 2026-12-27 — Block 02: Input Embeddings (Completed)

### 1. What are input embeddings?

Input embeddings convert discrete token IDs into dense numerical vectors that a neural network can process.

A model cannot directly perform mathematical operations on words such as `I`, `love`, or `AI`. A tokenizer first converts text into token IDs, and an embedding layer maps those IDs to vectors.

**Input pipeline:**

```text
Text → Tokens → Token IDs → Embedding Lookup → Embedding Vectors
```

In a Transformer, these token embeddings are subsequently combined with positional information before entering the Transformer layers.

### 2. Tokenization, vocabulary, and token IDs

Consider:

```python
sentence = "I love AI"

tokens = ["I", "love", "AI"]
token_ids = [1, 5, 10]  # Illustrative IDs
```

- **Tokenization:** Splitting text into units called tokens. A token may be a word, subword, character, or byte-level unit depending on the tokenizer.
- **Vocabulary:** The collection of token entries known to a tokenizer.
- **Token ID:** An integer identifier assigned to a vocabulary entry.
- **Subword tokenization:** Represents text using smaller units, helping handle rare words and unseen word combinations.

Common subword tokenization approaches include BPE (Byte Pair Encoding), WordPiece, and Unigram.

**Interview takeaway:** Token IDs are identifiers, not semantic values. ID 100 is not inherently more meaningful or important than ID 10. The embedding layer learns a vector associated with each ID.

### 3. What is an embedding matrix?

An embedding matrix is a lookup table containing one vector for each vocabulary entry.

Suppose:

- Vocabulary size (V = 11)
- Embedding dimension (D = 8)

Then the embedding matrix has shape:

```text
(V, D) = (11, 8)
```

It contains 11 rows—one per vocabulary entry—and 8 values in each row.

Total embedding parameters:

```text
11 × 8 = 88
```

General representation:

`E ∈ R^(V × D)`

where:
- (V) = vocabulary size.
- (D) = embedding dimension.
- (E) = embedding matrix.

For example, a vocabulary of 50,000 entries and an embedding dimension of 768 gives:

```text
50,000 × 768 = 38,400,000 embedding parameters
```

**Important:** Embedding dimension is the number of features in each token vector. It is not the number of tokens.

### 4. How are embedding values initialized?

In a simple model, embedding values are commonly initialized randomly and then learned during training.

PyTorch example:

```python
import torch
import torch.nn as nn

vocab_size = 11
embedding_dim = 8

embedding = nn.Embedding(vocab_size, embedding_dim)

print(embedding.weight.shape)
# torch.Size([11, 8])
```

The layer stores a trainable matrix. When token IDs are passed to it, it retrieves the corresponding rows.

The initial values are not manually assigned meanings. Training changes them so that they become useful for the model's objective.

Other setups can use pretrained embeddings or custom initialization; random initialization is the approach used in our small practical.

### 5. How does the model learn embeddings?

We trained a small neural network to predict the next token from a fixed-size context.

Example:

```text
Sentence: I love AI

Context (X): I love
Target (Y):  AI
```

The input (X) contains the IDs of the context tokens. The target (Y) is the ID of the next token.

For context size 2, a sliding context window can create examples such as:

| Context (X) | Target (Y) |
|---|---|
| I love | AI |
| love AI | is |
| AI is | useful |

These are illustrative training examples; the actual examples depend on the corpus and tokenizer.

#### Step A — Embedding lookup

```python
self.embedding = nn.Embedding(vocab_size, embedding_dim)

token_vectors = self.embedding(context_ids)
```

For a batch of 32 examples, context size 2, and embedding dimension 8:

```text
Input token IDs:    (32, 2)
After lookup:       (32, 2, 8)
```

Each of the two context tokens is represented by an 8-dimensional vector.

#### Step B — Combine the context vectors in our toy model

Our simple model uses the mean of the token embeddings:

```python
context_vector = token_vectors.mean(dim=1)
```

Suppose the two token vectors are:

```text
Token 1 = [0.2, 0.4, 0.6]
Token 2 = [0.4, 0.8, 0.2]
```

The element-wise average is:

```text
[0.3, 0.6, 0.4]
```

For our actual practical, each vector has 8 values, so averaging two vectors produces one 8-dimensional context vector.

Tensor shape:

```text
(32, 2, 8) → (32, 8)
```

**Why `dim=1`?** The tensor dimensions are batch, context-token position, and embedding feature. Axis 1 is the context-token axis, so `mean(dim=1)` averages across context tokens.

**Important limitation:** Mean pooling discards token order. It is a simple way to create one fixed-size context representation for this teaching model. A Transformer does not simply average its input embeddings; self-attention lets each token representation incorporate information from other positions.

#### Step C — Produce one logit per vocabulary entry

We define a linear output layer:

```python
self.output = nn.Linear(embedding_dim, vocab_size)

logits = self.output(context_vector)
return logits
```

A linear layer computes:

`Y = XWᵀ + b`

where (X) is the context vector, (W) is the trainable weight matrix, and (b) is the bias.

With embedding dimension 8 and vocabulary size 11:

```text
Input to linear layer:  (32, 8)
Output logits:          (32, 11)
```

There is one logit (raw score) for each possible next vocabulary token.

**Logits are not probabilities.** At inference time, softmax can convert them into a probability distribution:

```python
probabilities = torch.softmax(logits, dim=1)
```

For training with PyTorch's `nn.CrossEntropyLoss`, pass the raw logits and integer target IDs. CrossEntropyLoss applies the appropriate log-softmax calculation internally; do not apply softmax before passing logits to this loss.

### 6. How are the embeddings updated?

The model compares its predicted next-token scores with the correct target ID using a loss function.

```python
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, targets)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

A typical optimizer setup:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

The training sequence is:

```text
Input token IDs
      ↓
Embedding lookup
      ↓
Context representation
      ↓
Linear output layer
      ↓
Logits
      ↓
Cross-entropy loss
      ↓
Backpropagation (calculate gradients)
      ↓
Optimizer step (update parameters)
      ↓
Repeat over training batches
```

**Important distinction:**
- Backpropagation calculates gradients for trainable parameters.
- The optimizer uses those gradients to update parameters.
- In our model, both the embedding matrix and the output layer's weights and biases are trainable and can be updated.

The resulting embedding matrix is learned for the model, training data, and objective. It is not a universal dictionary of word meanings.

### 7. Complete practical model

This is the simplified model we used to understand the complete flow:

```python
class TinyNextTokenModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, context_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.output = nn.Linear(embedding_dim, vocab_size)
        self.context_size = context_size

    def forward(self, context_ids):
        token_vectors = self.embedding(context_ids)
        context_vector = token_vectors.mean(dim=1)
        logits = self.output(context_vector)
        return logits
```

The model is deliberately small: it teaches token-to-vector lookup and how an embedding table can be learned through next-token prediction. It is **not a Transformer** and does not implement attention or positional information.

### 8. Tensor-shape revision

For our practical:

- Batch size = 32
- Context size = 2
- Embedding dimension = 8
- Vocabulary size = 11

| Operation | Shape |
|---|---|
| Input token IDs | `(32, 2)` |
| Embedding lookup | `(32, 2, 8)` |
| Mean across context tokens | `(32, 8)` |
| Linear output logits | `(32, 11)` |
| Target token IDs | `(32,)` |

Remember the pattern:

`(batch, context) → (batch, context, embedding_dim) → (batch, embedding_dim) → (batch, vocabulary)`

### 9. PyTorch concepts clarified

**Why does `forward()` execute when we call `model(X)`?**

PyTorch's `nn.Module` implements `__call__()`. Calling the model invokes this machinery, which then calls the model's `forward()` method and handles module hooks. Prefer `model(X)` over calling `model.forward(X)` directly.

**What does `super().__init__()` do?**

It invokes the parent class constructor—in this case, `nn.Module`—to initialize PyTorch's module infrastructure. This enables parameter and submodule registration and methods such as `parameters()`, `train()`, `eval()`, and `to(device)`.

### 10. Connection to Transformer architecture

The input path of a typical Transformer can be represented as:

```text
Input text
   ↓
Tokenizer
   ↓
Token IDs
   ↓
Token embedding lookup
   ↓
Add positional information
   ↓
Transformer layers (attention + feed-forward blocks)
   ↓
Output projection / vocabulary scores
   ↓
Next-token probabilities during generation
```

**What this block gives us:** Every token ID now has a dense vector representation of a fixed dimension.

**What embeddings alone do not provide:** The basic lookup gives a token's initial vector; it does not by itself encode where the token occurs in the sequence. The next block will explore positional encoding and why position information matters.

### 11. Interview quick revision

**Q1. What is an embedding?**  
A dense numerical vector associated with a token ID, used as the model's input representation.

**Q2. What is an embedding matrix?**  
A trainable lookup table with one row per vocabulary entry and one column per embedding feature.

**Q3. What determines its shape?**  
Vocabulary size and embedding dimension: ((V, D)).

**Q4. Are embedding values initially meaningful?**  
Not necessarily. In our practical they start from random initialization and are adjusted through training.

**Q5. How does a model learn embeddings?**  
A training objective produces a loss; backpropagation calculates gradients; an optimizer updates the embedding parameters along with other trainable parameters.

**Q6. Token ID vs embedding: what is the difference?**  
A token ID is an integer label. An embedding is a vector retrieved using that label.

**Q7. What does `nn.Embedding` do?**  
It performs an efficient lookup of rows in a trainable embedding matrix using token IDs.

**Q8. Why did we use `mean(dim=1)`?**  
To combine the context token vectors into one fixed-size vector in our toy model. This loses order and is not the Transformer's self-attention mechanism.

**Q9. What are logits?**  
Raw, unnormalized scores for the possible output vocabulary tokens.

**Q10. Does backpropagation update only embeddings?**  
No. It calculates gradients for all trainable parameters involved in the loss, including the output layer.

**Q11. Do RNNs, LSTMs, and Transformers use embeddings?**  
They can all use embedding layers. Their main differences lie in how they process information across sequence positions.

**Q12. Are input embeddings the same as contextualized embeddings?**  
No. An embedding lookup supplies the initial token representation. Transformer layers update representations using surrounding context, producing contextualized representations.

### 12. Practical exercise completed

**Practical:** Build a tiny tokenizer and train input embeddings with next-token prediction using PyTorch.

The notebook covers:
1. A small text corpus and simple tokenizer.
2. Vocabulary creation and token-to-ID mapping.
3. Context-target training examples.
4. An embedding matrix with 8 dimensions per token.
5. A next-token model using `nn.Embedding` and `nn.Linear`.
6. Training with CrossEntropyLoss and Adam.
7. Comparing embedding values before and after training.
8. Predicting the next token and generating a short continuation.

**Key practical result:** We created an embedding lookup table of shape **11 × 8** (88 embedding parameters for the 11 vocabulary entries in this exercise) and trained it through a next-token prediction objective.

The notebook is a learning experiment, not a production language model. Its tiny corpus and mean-pooling architecture are intentionally simplified.

---

## Progress Tracker

| Topic | Status |
|---|---|
| Tokenization | Completed |
| Token IDs & Vocabulary | Completed |
| Input Embeddings | Completed |
| Positional Encoding | Pending |
| Self-Attention | Pending |
| Query, Key & Value | Pending |
| Scaled Dot-Product Attention | Pending |
| Multi-Head Attention | Pending |
| Feed-Forward Network | Pending |
| Residual Connections | Pending |
| Layer Normalization | Pending |
| Encoder & Decoder Architecture | Pending |
| Text Generation & Inference | Pending |

---

**Learning principle:** Understand deeply, implement practically, and revise confidently—not just memorize concepts.
