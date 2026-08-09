# dataset.py
import json
import os
import torch
import numpy as np
import pandas as pd
from .image_utils import process_image
from .text_utils import clean_and_normalize_teencode, process_vietnamese_text
from torch.utils.data import Dataset 
from .config import LABEL_MAP

class ViMMSDDataset(Dataset):
    def __init__(self, json_file_path, image_dir):
        with open(json_file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        super().__init__()
        self.data = data
        self.data_list = [item for key, item in self.data.items()]
        self.image_dir = image_dir
    

    def __len__(self):
        return len(self.data_list)


    def __getitem__(self, idx):
        item = self.data_list[idx]

        # pipeline cho xử lý văn bản
        raw_text = item.get('caption', '')
        clean_text = clean_and_normalize_teencode(raw_text)
        processed_text = process_vietnamese_text(clean_text)

        # pipeline xử lý hình ảnh
        img_path = os.path.join(self.image_dir, item['image'])
        img = process_image(img_path)
        img = np.transpose(img, (2, 0, 1))      # Chuyển từ HWC sang CHW

        # gán nhãn: One-hot coding
        label = torch.tensor(LABEL_MAP[item['label']], dtype=torch.long)

        return processed_text, torch.from_numpy(img).float(), label
    

