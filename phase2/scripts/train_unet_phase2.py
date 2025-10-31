import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import cv2
from tqdm import tqdm

# ✅ Add the root project directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from unet_model import UNet

# ==============================
# Configuration
# ==============================
DATASET_PATH_IMAGES = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"
DATASET_PATH_MASKS = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks"
SAVE_MODEL_PATH = "../models/unet_phase2.pth"
RESULTS_FOLDER = "../results/"
EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🖥️ Using device: {DEVICE}")

# ==============================
# Dataset Loader
# ==============================
class SpineDataset(Dataset):
    def __init__(self, images_path, masks_path):
        self.image_files = sorted(os.listdir(images_path))
        self.mask_files = sorted(os.listdir(masks_path))
        self.images_path = images_path
        self.masks_path = masks_path

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.images_path, self.image_files[idx])
        mask_path = os.path.join(self.masks_path, self.mask_files[idx])

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) / 255.0
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) / 255.0

        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return image, mask

# ==============================
# Loss Functions
# ==============================
def dice_loss(pred, target, smooth=1e-6):
    pred = pred.contiguous()
    target = target.contiguous()
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    return 1 - ((2. * intersection + smooth) /
                (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)).mean()

def combined_loss(pred, target):
    bce = nn.BCEWithLogitsLoss()(pred, target)
    dice = dice_loss(torch.sigmoid(pred), target)
    return bce + dice

# ==============================
# Training Function
# ==============================
def train():
    print("\n🚀 Script started. Loading dataset...")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    dataset = SpineDataset(DATASET_PATH_IMAGES, DATASET_PATH_MASKS)
    print(f"🗃️ Total samples found: {len(dataset)}")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = UNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    all_losses = []

    for epoch in range(EPOCHS):
        print(f"\n📘 Epoch [{epoch + 1}/{EPOCHS}]")
        total_loss = 0.0

        for batch_idx, (images, masks) in enumerate(dataloader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = combined_loss(outputs, masks)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"🧠 Batch {batch_idx}/{len(dataloader)} - Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        all_losses.append(avg_loss)
        print(f"✅ Epoch {epoch + 1} complete. Avg Loss: {avg_loss:.4f}")
        
    print("\n💾 Saving model...")
    torch.save(model.state_dict(), SAVE_MODEL_PATH)
    print("✅ Model saved successfully!")

if __name__ == '__main__':
    train()
