# -*- coding: utf-8 -*-
"""
Created on Sat Dec 27 16:49:27 2025

@author: harsh
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================================================
# PROBLEM STATEMENT REQUIREMENT: "Mask handling"
# Helper function to identify padding tokens (ID 0) and create a binary mask.
# ==================================================================================

def create_padding_mask(seq, pad_token_id=0):
    """
    Creates a mask for the padding token.
    Args:
        seq: (batch_size, seq_len) - Input Token IDs
    Returns:
        mask: (batch_size, 1, 1, seq_len) - Binary mask (1 for Mask, 0 for Keep)
    """
    # Create mask where 1 indicates padding
    mask = (seq == pad_token_id).astype(float)
    
    # Reshape for broadcasting with Multi-Head Attention:
   # We expand dimensions to (batch_size, 1, 1, seq_len) to allow broadcasting.
   # This ensures the mask applies to all 'num_heads' and all 'query' positions
    return mask[:, np.newaxis, np.newaxis, :]

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model: The total dimension of the model (e.g., 64).
            num_heads: Number of parallel heads.
        """
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads  # by using num_heads = 1 we can attain SingleHeadAttention as specified in problem statement
        self.d_k = d_model // num_heads # Dimension per head
        
        # ==========================================================================
        # PROBLEM STATEMENT REQUIREMENT: "Code queries, keys, and values operations"
        # We simulate the linear weight matrices (Wq, Wk, Wv) that project inputs.
        # Here we use random initialization for demonstration.
        # ==========================================================================
        np.random.seed(42)
        self.W_q = np.random.randn(d_model, d_model)
        self.W_k = np.random.randn(d_model, d_model)
        self.W_v = np.random.randn(d_model, d_model)
        self.W_o = np.random.randn(d_model, d_model)

    def split_heads(self, x, batch_size):
        """
        Split the last dimension into (num_heads, depth).
        Result shape: (batch_size, num_heads, seq_len, depth)
        """
        x = x.reshape(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)

#   "Implement the scaled dot-product attention mechanism"
    def scaled_dot_product_attention(self, q, k, v, mask):
        """
        Calculates attention scores.
        q, k, v shape: (batch_size, num_heads, seq_len, depth)
        """
        # 1. Matmul Q * K^T
        # We swap the last two axes of K to perform the matrix multiplication.
        matmul_qk = np.matmul(q, k.swapaxes(-1, -2))  
        
        # 2. Softmax Scaling exp(x) / sum(exp(x))
        dk = q.shape[-1]
        scaled_attention_logits = matmul_qk / np.sqrt(dk)
        
        # 3. Mask
        if mask is not None:
            # mask is (batch, 1, 1, seq_len), broadcasts to (batch, heads, seq, seq)
            scaled_attention_logits += (mask * -1e9)  
            
        # 4. Softmax
        # Subtract max for stability
        scaled_attention_logits = scaled_attention_logits - np.max(scaled_attention_logits, axis=-1, keepdims=True)
        attention_weights = np.exp(scaled_attention_logits)
        attention_weights = attention_weights / np.sum(attention_weights, axis=-1, keepdims=True)
        
       # 5. Weighted Sum Operation (Weights x Values)
        # Formula: Attention * V
        output = np.matmul(attention_weights, v)
        
        return output, attention_weights

    def forward(self, q, k, v, mask=None):
        batch_size = q.shape[0]

        # 1. Linear Projections (Simulated)
        q = np.dot(q, self.W_q)
        k = np.dot(k, self.W_k)
        v = np.dot(v, self.W_v)

        # 2. Split Heads
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)

        # 3. Scaled Dot-Product Attention
        scaled_attention, attention_weights = self.scaled_dot_product_attention(q, k, v, mask)

        # 4. Concatenate Heads
        # transpose back to (batch, seq_len, num_heads, depth)
        scaled_attention = scaled_attention.transpose(0, 2, 1, 3)
        # reshape to (batch, seq_len, d_model)
        concat_attention = scaled_attention.reshape(batch_size, -1, self.d_model)

        # 5. Final Linear Layer
        output = np.dot(concat_attention, self.W_o)

        return output, attention_weights

def visualize(attention_weights, tokens, head_id=0):
    """
    Visualizes one specific head's attention.
    """
    # attention_weights shape: (batch, num_heads, seq_len, seq_len)
    # We grab the first sentence in batch, and the requested head
    weights = attention_weights[0][head_id]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(weights, annot=True, cmap='viridis', fmt=".2f",
                xticklabels=tokens, yticklabels=tokens)
    plt.xlabel("Key Positions")
    plt.ylabel("Query Positions")
    plt.title(f"Attention Heatmap (Head {head_id})")
    plt.show()

# --- TEST INPUT & EXECUTION ---
if __name__ == "__main__":
    print("--- 1. Setting Up Test Input ---")
    
    # STEP 1: Define specific Tokens
    # "The" "cat" "sat" "[PAD]" "[PAD]"
    # IDs: 10, 20, 30, 0, 0
    tokens_text = ["The", "cat", "sat", "[PAD]", "[PAD]"]
    input_ids = np.array([[10, 20, 30, 0, 0]]) 
    
    print(f"Sentence: {tokens_text}")
    print(f"Token IDs: {input_ids}")

    # STEP 2: Create Mask
    # We expect 1s at the end where the 0s are
    mask = create_padding_mask(input_ids)
    print(f"Mask Shape: {mask.shape}") # Should be (1, 1, 1, 5)

    # STEP 3: Create Fake Embeddings
    # We act as if these IDs have already been turned into vectors
    # Shape: (batch_size=1, seq_len=5, d_model=8)
    d_model = 8 
    seq_len = input_ids.shape[1]
    
    np.random.seed(99)
    # Random embeddings for our 5 words
    embedding_input = np.random.randn(1, seq_len, d_model)

    print("\n--- 2. Running Single-Head Mode ---")
    # To satisfy the basic requirement, we just set heads=1
    single_head_layer = MultiHeadAttention(d_model=d_model, num_heads=1)
    output, weights_single = single_head_layer.forward(embedding_input, embedding_input, embedding_input, mask)
    print("Single Head - Output Shape:", output.shape) # (1, 5, 8)
    print("Single Head - Weights Shape:", weights_single.shape) # (1, 1, 5, 5)
    visualize(weights_single, tokens_text, head_id=0)

    print("\n--- 3. Running Multi-Head Mode ---")
    
    # This splits the 8 dimensions into 2 heads of 4 dimensions each
    multi_head_layer = MultiHeadAttention(d_model=d_model, num_heads=2)
    output, weights_multi = multi_head_layer.forward(embedding_input, embedding_input, embedding_input, mask)
    print("Multi Head - Output Shape:", output.shape)
    print("Multi Head - Weights Shape:", weights_multi.shape) # (1, 2, 5, 5)
    
    # Visualize Head 0 and Head 1
    visualize(weights_multi, tokens_text, head_id=0)
    visualize(weights_multi, tokens_text, head_id=1)
