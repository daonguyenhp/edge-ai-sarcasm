# blocks.py
import torch
import torch.nn as nn
from torchinfo import summary
from .config import WIDTH_MULTIPLIER

# The Standard Convolution Layer
class Conv(nn.Module):
    def __init__(self, first=False):
        super().__init__()

        if first:
            in_channels = 3
            out_channels = int(32*WIDTH_MULTIPLIER)
            kernel_size = 3
            stride = 2
            padding = 1
        else:
            # other conv classes here
            in_channels  = int(320*WIDTH_MULTIPLIER)
            out_channels = int(512*WIDTH_MULTIPLIER)
            kernel_size = 1
            stride = 1
            padding = 0
        
        self.conv = nn.Conv2d(in_channels=in_channels,
                              out_channels=out_channels, 
                              kernel_size=kernel_size,
                              stride=stride, 
                              padding=padding, 
                              bias=False)

        self.bn = nn.BatchNorm2d(num_features=out_channels)
        self.relu6 = nn.ReLU6()

    
    def forward(self, x):
        x = self.relu6(self.bn(self.conv(x)))
        return x
    

# Inverted Residual Block for Stride 2
class InvResidualS2(nn.Module):
    def __init__(self, in_channels, out_channels, t):
        super().__init__()

        in_channels  = int(in_channels*WIDTH_MULTIPLIER)
        out_channels = int(out_channels*WIDTH_MULTIPLIER)

        self.pwconv0 = nn.Conv2d(in_channels=in_channels,
                                 out_channels=in_channels*t,
                                 kernel_size=1, 
                                 stride=1, 
                                 bias=False)
        
        self.bn_pwconv0 = nn.BatchNorm2d(num_features=in_channels*t)

        self.dwconv = nn.Conv2d(in_channels=in_channels*t,   
                                out_channels=in_channels*t, 
                                kernel_size=3,           
                                stride=2, 
                                padding=1,
                                groups=in_channels*t,        
                                bias=False)
        
        self.bn_dwconv = nn.BatchNorm2d(num_features=in_channels*t)
        
        self.pwconv1 = nn.Conv2d(in_channels=in_channels*t,   
                                 out_channels=out_channels, 
                                 kernel_size=1, 
                                 stride=1, 
                                 bias=False)
        
        self.bn_pwconv1 = nn.BatchNorm2d(num_features=out_channels)
        
        self.relu6 = nn.ReLU6()
    

    def forward(self, x):        
        x = self.pwconv0(x)
        x = self.bn_pwconv0(x)
        x = self.relu6(x)
        x = self.dwconv(x)
        x = self.bn_dwconv(x)
        x = self.relu6(x)
        x = self.pwconv1(x)
        x = self.bn_pwconv1(x)
        
        return x
    

# Inverted Residual Block for Stride 1
class InvResidualS1(nn.Module):
    def __init__(self, in_channels, out_channels, t):
        super().__init__()

        in_channels  = int(in_channels*WIDTH_MULTIPLIER)
        out_channels = int(out_channels*WIDTH_MULTIPLIER)

        self.in_channels  = in_channels
        self.out_channels = out_channels

        self.pwconv0 = nn.Conv2d(in_channels=in_channels,
                                 out_channels=in_channels*t,
                                 kernel_size=1, 
                                 stride=1, 
                                 bias=False)
        
        self.bn_pwconv0 = nn.BatchNorm2d(num_features=in_channels*t)

        self.dwconv = nn.Conv2d(in_channels=in_channels*t,   
                                out_channels=in_channels*t, 
                                kernel_size=3,           
                                stride=1, 
                                padding=1,
                                groups=in_channels*t,        
                                bias=False)
        
        self.bn_dwconv = nn.BatchNorm2d(num_features=in_channels*t)
        
        self.pwconv1 = nn.Conv2d(in_channels=in_channels*t,   
                                 out_channels=out_channels, 
                                 kernel_size=1, 
                                 stride=1, 
                                 bias=False)
        
        self.bn_pwconv1 = nn.BatchNorm2d(num_features=out_channels)
        
        self.relu6 = nn.ReLU6()
    

    def forward(self, x): 
        if self.in_channels == self.out_channels:  
            residual = x  

        x = self.pwconv0(x)
        x = self.bn_pwconv0(x)
        x = self.relu6(x)
        x = self.dwconv(x)
        x = self.bn_dwconv(x)
        x = self.relu6(x)
        x = self.pwconv1(x)
        x = self.bn_pwconv1(x)
        
        if self.in_channels == self.out_channels:
            x = x + residual 
            
        return x