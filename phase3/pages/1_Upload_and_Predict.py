import streamlit as st
import torch
from PIL import Image
import numpy as np
import os
import sys

# Add project root to import unet_model
sys.path.append(os.path.abspath(".."))
from unet_model import UNet

# Dice score function
def dice_score(pred, target):
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    intersection = np.sum(pred_flat * target_flat)
    return (2. * intersection) / (np.sum(pred_flat) + np.sum(target_flat) + 1e-8)

# Page setup
st.set_page_config(page_title="Upload & Predict", layout="wide")
st.title("📤 Upload MRI and Predict")
st.markdown("Upload an MRI slice (`.png`) to generate its segmentation mask using the trained U-Net model.")

# Load trained model
model_path = r"C:\Users\adith\spine_stenosis_project\phase2\models\unet_phase2.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet()
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# Upload MRI image
uploaded_file = st.file_uploader("Upload an MRI slice (.png)", type=["png"])

if uploaded_file:
    filename = uploaded_file.name
    # Load original MRI
    image = Image.open(uploaded_file).convert("L")
    img_resized = image.resize((128, 128))  # Resize to model input
    img_np = np.array(img_resized) / 255.0
    tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        pred = model(tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()
        pred_bin = (pred > 0.5).astype(np.uint8)
        mask_img = Image.fromarray(pred_bin * 255).resize(image.size)

    # Optionally load GT mask if available
    gt_path = os.path.join(r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks", filename)
    gt_img = None
    dice = None
    if os.path.exists(gt_path):
        gt_img = Image.open(gt_path).convert("L")
        gt_np = (np.array(gt_img.resize(image.size)) > 127).astype(np.uint8)
        dice = dice_score(pred_bin, gt_np)

    # Display images
    st.subheader("🔍 Visual Comparison")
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

    if dice is not None:
        st.success(f"✅ Dice Score: `{dice:.4f}`")
