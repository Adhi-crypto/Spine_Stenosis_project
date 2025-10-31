import torch
import os
from PIL import Image
import numpy as np
import sys
import matplotlib.pyplot as plt

# Setup import path for UNet
sys.path.append(os.path.abspath("."))
from unet_model import UNet

# Dice score function
def dice_score(pred, target):
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    intersection = np.sum(pred_flat * target_flat)
    return (2. * intersection) / (np.sum(pred_flat) + np.sum(target_flat) + 1e-8)

# Paths
images_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"
masks_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks"
model_path = r"C:\Users\adith\spine_stenosis_project\phase2\models\unet_phase2.pth"
pred_dir = r"C:\Users\adith\spine_stenosis_project\phase2\results\batch_predictions"

# Create predictions folder if it doesn't exist
os.makedirs(pred_dir, exist_ok=True)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet()
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# Pick a single test image
test_file = "100_t1_slice_172.png"  # change as needed
img_path = os.path.join(images_dir, test_file)

if not os.path.exists(img_path):
    raise FileNotFoundError(f"Test image not found at: {img_path}")

# Load image
image = Image.open(img_path).convert("L")
img_np = np.array(image) / 255.0
tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    pred = model(tensor)
    pred = torch.sigmoid(pred).squeeze().cpu().numpy()
    pred_bin = (pred > 0.5).astype(np.uint8)
    mask_img = Image.fromarray(pred_bin * 255)

# Save predicted mask
save_path = os.path.join(pred_dir, test_file)
mask_img.save(save_path)
print(f"✅ Prediction saved at: {save_path}")

# Load Ground Truth if available
gt_img = None
dice = None
gt_path = os.path.join(masks_dir, test_file)
if os.path.exists(gt_path):
    gt_img = Image.open(gt_path).convert("L")
    gt_np = (np.array(gt_img.resize(image.size)) > 127).astype(np.uint8)
    dice = dice_score(pred_bin, gt_np)
    print(f"Dice Score: {dice:.4f}")
else:
    print("Ground truth mask not found, skipping Dice score.")

# ----------------------
# Visualization
# ----------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Original MRI")
plt.axis('off')

plt.subplot(1, 3, 2)
if gt_img:
    plt.imshow(gt_img, cmap='gray')
    plt.title("Ground Truth Mask")
else:
    plt.text(0.5, 0.5, 'GT Not Available', ha='center', va='center', fontsize=12)
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(mask_img, cmap='gray')
plt.title("Predicted Mask")
plt.axis('off')

plt.tight_layout()
plt.show()
