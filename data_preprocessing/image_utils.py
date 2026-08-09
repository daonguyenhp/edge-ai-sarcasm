# image_utils.py
import cv2
from glob import glob
import os
import numpy as np
from data_preprocessing.config import IMAGE_SIZE

def process_images_opencv(folder_path):
    processed_images = []
    paths = []

    patterns = ["*.jpg", "*.jpeg", "*.png"]
    for p in patterns:
        paths.extend(glob(os.path.join(folder_path, p)))
    
    for p in sorted(paths): 
        img = cv2.imread(p)  # keeps alpha if present 
        
        if img is not None: 
            # Chuyển đổi BGR sang RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            img = (img.astype(np.float32) / 127.5) - 1.0
        
            processed_images.append(img)
    
    return np.array(processed_images)


def process_image(image_path):
    img = cv2.imread(image_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    img = (img.astype(np.float32) / 127.5) - 1.0

    # h, w, c = img.shape
    # img = img.reshape(1, h, w, c)

    return img