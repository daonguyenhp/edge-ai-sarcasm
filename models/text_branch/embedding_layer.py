# 02_embedding_layer.py

import torch
import torch.nn as nn
import numpy as np

# CustomEmbedding
class CustomEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, input_indices):
        # input_indices: [Batch_size, Seq_len]
        return self.embedding(input_indices)


# FastTextProxy
# Vietnamese: intasll "text" instead of "bin"
class FastTextProxy(nn.Module):
    def __init__(self, pretrained_vectors):
        super().__init__()

        self.embedding = nn.Embedding.from_pretrained(pretrained_vectors, freeze=True)

    def forward(self, input_indices):
        # Output: (Bacth, Seq, 300)
        return self.embedding(input_indices)
    

# HybridEmbedding
class HybridEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, pretrained_vectors, final_dim):
        super().__init__()

        self.custom_module = CustomEmbedding(vocab_size, embed_dim)
        self.ft_module = FastTextProxy(pretrained_vectors)

        # The dimesion of FastText (often 300)
        ft_dim = pretrained_vectors.shape[1]
        # (embed_dim_custom + 300) -> final_dim
        self.result = nn.Linear(embed_dim + ft_dim, final_dim)
    

    def forward(self, idx_custom, idx_ft):
        v1 = self.custom_module(idx_custom)         # [Batch, Seq, embed_dim_custom]
        v2 = self.ft_module(idx_ft)                 # [Batch, Seq, 300]

        combined = torch.cat((v1, v2), dim=-1)

        # Compress to the final_dim
        return self.result(combined)