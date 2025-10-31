import streamlit as st
import torch
from PIL import Image
import numpy as np
import os
import sys
import random

# ------------------------
# Add project root to import unet_model
# ------------------------
sys.path.append(os.path.abspath(".."))
from unet_model import UNet

# ------------------------
# Dice score function
# ------------------------
def dice_score(pred, target):
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    intersection = np.sum(pred_flat * target_flat)
    return (2. * intersection) / (np.sum(pred_flat) + np.sum(target_flat) + 1e-8)

# ------------------------
# Page setup
# ------------------------
st.set_page_config(page_title="Random Prediction Demo", layout="wide")
st.title("🧠 Random Prediction Demo")
st.markdown("View a randomly selected test case with dynamically predicted segmentation mask.")

# ------------------------
# Paths
# ------------------------
images_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"
masks_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks"
model_path = r"C:\Users\adith\spine_stenosis_project\phase2\models\unet_phase2.pth"

# ------------------------
# Load trained model
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet()
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# ------------------------
# Button to pick another random case
# ------------------------
if st.button("🔁 Show Another Random Prediction"):
    try:
        st.experimental_rerun()
    except RuntimeError:
        pass

# ------------------------
# Pick random MRI image
# ------------------------
all_images = [f for f in os.listdir(images_dir) if f.lower().endswith(".png")]
if not all_images:
    st.error("No images found in dataset!")
else:
    filename = random.choice(all_images)
    img_path = os.path.join(images_dir, filename)
    gt_path = os.path.join(masks_dir, filename)

    # Load MRI image
    image = Image.open(img_path).convert("L")
    img_resized = image.resize((128, 128))  # resize to model input
    img_np = np.array(img_resized) / 255.0
    tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    # Predict mask
    with torch.no_grad():
        pred = model(tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()
        pred_bin = (pred > 0.5).astype(np.uint8)
        mask_img = Image.fromarray(pred_bin * 255).resize(image.size)

    # Load GT mask if exists
    gt_img = None
    dice = None
    if os.path.exists(gt_path):
        gt_img = Image.open(gt_path).convert("L")
        gt_np = (np.array(gt_img.resize(image.size)) > 127).astype(np.uint8)
        dice = dice_score(pred_bin, gt_np)

    # ------------------------
    # Display images side by side
    # ------------------------
    st.subheader(f"Random Case: `{filename}`")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(image, caption="Original MRI", use_container_width=True)
    with col2:
        if gt_img:
            st.image(gt_img, caption="Ground Truth Mask", use_container_width=True)
        else:
            st.markdown("_Ground Truth Not Available_")
    with col3:
        st.image(mask_img, caption="Predicted Mask", use_container_width=True)

    # Dice score output
    if dice is not None:
        st.success(f"✅ Dice Score: `{dice:.4f}`")
