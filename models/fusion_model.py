import torch
import torch.nn as nn

class MultimodalModel(nn.Module):
    def __init__(self, text_branch, image_branch, text_out_channels, image_out_channels):
        super().__init__()

        self.text_branch = text_branch
        self.image_branch = image_branch

        # text_out_channels + image_out_channels
        fusion_dim = text_out_channels + image_out_channels

        self.classifier = nn.Sequential(
            nn.Linear(in_features=fusion_dim, out_features=128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(in_features=128, out_features=4)  # 4 classes: not/text/image/multi-sarcasm
        )

    
    def forward(self, text_idx_custom, text_idx_ft, image_input):
        text_features = self.text_branch(text_idx_custom, text_idx_ft)

        image_features = self.image_branch(image_input)

        combined = torch.cat((text_features, image_features), dim=1)

        out = self.classifier(combined)

        return out