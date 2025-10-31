import sys
import os

# Add project root to sys.path so unet_model can be imported
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from unet_model import UNet
import torch
from PIL import Image
import numpy as np
from tqdm import tqdm
import pandas as pd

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

# Optional: store Dice scores
dice_scores = []

# Loop over all images
for filename in tqdm(os.listdir(images_dir)):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    # Load MRI image
    img_path = os.path.join(images_dir, filename)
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
    save_path = os.path.join(pred_dir, filename)
    mask_img.save(save_path)

    # Compute Dice score if GT exists
    gt_path = os.path.join(masks_dir, filename)
    dice = None
    if os.path.exists(gt_path):
        gt_img = Image.open(gt_path).convert("L")
        gt_np = (np.array(gt_img.resize(image.size)) > 127).astype(np.uint8)
        dice = dice_score(pred_bin, gt_np)
        dice_scores.append((filename, dice))

# Save Dice scores CSV if any
if dice_scores:
    df = pd.DataFrame(dice_scores, columns=["image", "dice_score"])
    df.to_csv(os.path.join(pred_dir, "dice_scores.csv"), index=False)

print("\n✅ Batch prediction complete!")
print(f"Predicted masks saved in: {pred_dir}")
if dice_scores:
    print(f"Dice scores saved in: {os.path.join(pred_dir, 'dice_scores.csv')}")
