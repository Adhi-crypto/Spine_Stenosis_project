import os
import sys
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Add root folder to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from unet_model import UNet

# ==== Configuration ====
MODEL_PATH = "../models/unet_phase2.pth"
IMAGE_PATH = "../dataset/images/88_t2_slice_111.png"
MASK_PATH  = "../dataset/masks/88_t2_slice_111.png"
input_filename = os.path.basename(IMAGE_PATH)  # e.g., 100_t1_slice_109.png
predicted_name = f"pred_{input_filename}"
OUTPUT_PATH = os.path.join("../results", predicted_name)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== Load & Preprocess ====
def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (128, 128))
    image = image / 255.0
    tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor.to(DEVICE), image

def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (128, 128))
    mask = (mask / 255.0).astype(np.float32)
    return mask

# ==== Dice Score ====
def compute_dice(pred, target, smooth=1e-6):
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    intersection = np.sum(pred_flat * target_flat)
    return (2. * intersection + smooth) / (np.sum(pred_flat) + np.sum(target_flat) + smooth)

# ==== Predict & Evaluate ====
def predict():
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    input_tensor, orig_image = load_image(IMAGE_PATH)
    ground_truth = load_mask(MASK_PATH)
    print(f"📏 Ground truth white pixels: {np.sum(ground_truth)}")


    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        pred_mask_bin = (pred_mask > 0.3).astype(np.uint8)
        print(f"🔍 Predicted white pixels: {np.sum(pred_mask_bin)}")


    # Save prediction
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    cv2.imwrite(OUTPUT_PATH, pred_mask_bin * 255)
    print(f"✅ Saved predicted mask at: {OUTPUT_PATH}")


    # Compute Dice Score
    dice = compute_dice(pred_mask_bin, ground_truth)
    print(f"\n🎯 Dice Score: {dice:.4f}")

    # Display
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("Input MRI")
    plt.imshow(orig_image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(ground_truth, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Predicted Mask")
    plt.imshow(pred_mask_bin, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    predict()
