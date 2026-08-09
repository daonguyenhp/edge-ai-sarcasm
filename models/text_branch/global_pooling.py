# 04_global_pooling.py

import torch
import torch.nn as nn

class GlobalPooling(nn.Module):
    def __init__(self, pool_type='max'):
        super().__init__()
        self.pool_type = pool_type.lower()

        if self.pool_type == 'max':
            self.pool = nn.AdaptiveMaxPool1d(output_size=1)
        elif self.pool_type == 'avg':
            self.pool = nn.AdaptiveAvgPool1d(output_size=1)
        else:
            raise ValueError("Tham số pool_type chỉ hỗ trợ 'max' hoặc 'avg'")
    

    def forward(self, x):
        # Input: [batch_size, out_channels, sequence_length]
        x = self.pool(x)
        x = x.squeeze(dim=-1)
        return x