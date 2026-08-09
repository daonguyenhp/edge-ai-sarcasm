# mobilenet.py

# CHECK THE PARA
# mobilenetv2 = MobileNetV2()
# summary(mobilenetv2, input_size=(BATCH_SIZE, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE))

import torch
import torch.nn as nn
from .blocks import Conv, InvResidualS2, InvResidualS1

class MobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()

        # Input shape: 3x112x112
        self.first_conv = Conv(first=True)

        # Input shape: 32x56x56
        self.inv_residual0 = InvResidualS1(in_channels=32, 
                                           out_channels=16, 
                                           t=1)
        
        # Input shape: 16x56x56
        self.inv_residual1 = nn.ModuleList([InvResidualS2(in_channels=16, 
                                                          out_channels=24, 
                                                          t=6)])

        self.inv_residual1.append(InvResidualS1(in_channels=24, 
                                                out_channels=24, 
                                                t=6))
        
         # Input shape: 24x28x28
        self.inv_residual2 = nn.ModuleList([InvResidualS2(in_channels=24, 
                                                          out_channels=32, 
                                                          t=6)])
        
        for _ in range(2):
            self.inv_residual2.append(InvResidualS1(in_channels=32, 
                                                    out_channels=32, 
                                                    t=6))
        
        # Input shape: 32x14x14
        self.inv_residual3 = nn.ModuleList([InvResidualS2(in_channels=32, 
                                                          out_channels=64, 
                                                          t=6)])

        for _ in range(3):
            self.inv_residual3.append(InvResidualS1(in_channels=64, 
                                                    out_channels=64, 
                                                    t=6))
        
        # Input shape: 64x7x7
        self.inv_residual4 = nn.ModuleList([InvResidualS1(in_channels=64, 
                                                          out_channels=96, 
                                                          t=6)])
        
        for _ in range(2):
            self.inv_residual4.append(InvResidualS1(in_channels=96, 
                                                    out_channels=96, 
                                                    t=6))
        
        # Input shape: 96x7x7
        self.inv_residual5 = nn.ModuleList([InvResidualS2(in_channels=96, 
                                                          out_channels=160, 
                                                          t=6)])
        
        for _ in range(2):
            self.inv_residual5.append(InvResidualS1(in_channels=160, 
                                                    out_channels=160, 
                                                    t=6))
        
        # Input shape: 160x4x4
        self.inv_residual6 = nn.ModuleList([InvResidualS1(in_channels=160, 
                                                          out_channels=320, 
                                                          t=6)])
        
        # Input shape: 320x4x4 
        self.last_conv = Conv(first=False)
        
        # Input shape: 512x4x4 -> Output: 512x1x1
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))       
        self.dropout = nn.Dropout(p=0.2)                         

        # [delete]     
        # self.fc = nn.Linear(in_features=512, out_features=1000)
    

    def forward(self, x):
        x = self.first_conv(x)
        x = self.inv_residual0(x)
            
        for i, layer in enumerate(self.inv_residual1):
            x = layer(x)
            
        for i, layer in enumerate(self.inv_residual2):
            x = layer(x)
            
        for i, layer in enumerate(self.inv_residual3):
            x = layer(x)
            
        for i, layer in enumerate(self.inv_residual4):
            x = layer(x)
            
        for i, layer in enumerate(self.inv_residual5):
            x = layer(x)
        
        for i, layer in enumerate(self.inv_residual6):
            x = layer(x)
        
        x = self.last_conv(x)
        
        x = self.avgpool(x)
        
        x = torch.flatten(x, start_dim=1)
        
        x = self.dropout(x)
        
        # x = self.fc(x)
                
        return x