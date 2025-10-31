import os
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np

# =========================
# Dataset Class
# =========================
class SpineDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(image_dir))   # sort to maintain order
        self.masks = sorted(os.listdir(mask_dir))     # sort to maintain order
        self.transform = transform

        assert len(self.images) == len(self.masks), "Mismatch between images and masks!"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
        
        # Load image & mask
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Normalize to [0, 1]
        image = image / 255.0
        mask = mask / 255.0

        # Add channel dimension (C, H, W)
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        # Convert to torch tensors
        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32)

        return image, mask

# =========================
# Load Dataset and Test
# =========================

# Set Paths (your provided ones)
image_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"
mask_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks"

# Create Dataset & DataLoader
dataset = SpineDataset(image_dir, mask_dir)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

# Test Loading
for images, masks in dataloader:
    print(f"✅ Image batch shape: {images.shape}")
    print(f"✅ Mask batch shape: {masks.shape}")
    break
