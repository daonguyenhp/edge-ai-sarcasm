# 03_conv1d_extractor.py

import torch
import torch.nn as nn

class Conv1dExtractor(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        # Extract features
        self.conv_layer = nn.Conv1d(in_channels=in_channels,
                                 out_channels=out_channels,
                                 kernel_size=kernel_size, 
                                 stride=1, 
                                 padding=kernel_size // 2)
        
        self.relu = nn.ReLU()

    
    def forward(self, x):
        # x shape should be (batch_size, channels, sequence_length)
        # 02_embedding: (batch_size, sequence_length, channels) --> expection
        x = x.permute(0, 2, 1)

        x = self.conv_layer(x)
        x = self.relu(x)
        return x

