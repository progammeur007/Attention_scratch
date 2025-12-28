# Scaled Dot-Product Attention with Multi-Head Support

## 📌 Project Overview
This repository contains a low-level, **NumPy-only implementation** of the Self-Attention mechanism, the mathematical core of Transformer architectures. 

Unlike standard library calls (e.g., `torch.nn.MultiheadAttention`), this project implements the mathematical operations **from scratch** to demonstrate a deep understanding of:
* **Query, Key, Value (Q, K, V)** projections.
* **Scaled Dot-Product** scoring.
* **Softmax** probability distribution with numerical stability.
* **Masking** for variable-length sequences (Padding Masks).

## 🚀 Key Features
* **Zero-Framework Dependency:** Built entirely on NumPy linear algebra operations.
* **Multi-Head Support:** Configurable architecture that supports both Single-Head (standard) and Multi-Head attention.
* **Automatic Masking:** Logic to automatically detect padding tokens (`ID: 0`) and generate the correct binary masks.
* **Batched Processing:** Vectorized operations (`np.matmul`) to handle batched inputs efficiently.
* **Visualization:** Integrated Seaborn heatmaps to inspect attention weights and verify masking behavior.

---

## 🛠️ Installation & Execution

### 1. Dependencies
The project requires Python 3.x and the following standard libraries:
```bash
pip install numpy matplotlib seaborn
```
2. Running the Model
Execute the script to run the internal test suite, which generates random embeddings, applies masks, and visualizes the attention scores.
```bash
python attention.py
```
📊 Results & Analysis
When running the script, the system simulates a batch containing the sentence:

["The", "cat", "sat", "[PAD]", "[PAD]"]

1. Console Output
The logs verify that the tensor shapes are correct for both Single-Head and Multi-Head configurations.
```bash
--- 1. Setting Up Test Input ---
Sentence: ['The', 'cat', 'sat', '[PAD]', '[PAD]']
Token IDs: [[10 20 30  0  0]]
Mask Shape: (1, 1, 1, 5)

--- 2. Running Single-Head Mode ---
Single Head - Output Shape: (1, 5, 8)
Single Head - Weights Shape: (1, 1, 5, 5)

--- 3. Running Multi-Head Mode (Bonus) ---
Multi Head - Output Shape: (1, 5, 8)
Multi Head - Weights Shape: (1, 2, 5, 5)
```
