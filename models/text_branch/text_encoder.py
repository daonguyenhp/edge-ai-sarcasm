import torch
import torch.nn as nn

from .embedding_layer import HybridEmbedding
from .conv1d_extractor import Conv1dExtractor
from .global_pooling import GlobalPooling

class TextEncoder(nn.Module):
    def __init__(self, 
                 vocab_size: int,
                 embed_dim: int,
                 pretrained_vectors: torch.Tensor,
                 final_dim: int,
                 out_channels: int,
                 kernel_size: int,
                 pool_type: str = 'max'):
        
        super().__init__()

        self.embedding_block = HybridEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            pretrained_vectors=pretrained_vectors,
            final_dim=final_dim
        )

        self.conv1d_block = Conv1dExtractor(
            in_channels=final_dim,
            out_channels=out_channels,
            kernel_size=kernel_size
        )

        self.pooling_block = GlobalPooling(pool_type=pool_type)

    
    def forward(self, idx_custom, idx_ft):
        # Shape đầu vào: [Batch_size, Seq_len] cho cả 2 nhánh
        # Shape đầu ra: [Batch_size, Seq_len, final_dim]
        x = self.embedding_block(idx_custom, idx_ft)

        # Shape đầu ra: [Batch_size, conv_out_channels, Seq_len]
        x = self.conv1d_block(x)

        # Shape đầu ra cuối cùng: [Batch_size, conv_out_channels]
        x = self.pooling_block(x)

        return x