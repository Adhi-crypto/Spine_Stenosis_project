import streamlit as st
import pandas as pd
import os
from PIL import Image

# ------------------------
# Page Setup
# ------------------------
st.set_page_config(page_title="Batch Results", layout="wide")
st.title("📊 Batch Prediction Results")
st.markdown("""
This page displays the results of batch predictions performed on the Spine MRI dataset.  
View Dice scores, and click to preview **Original MRI**, **Ground Truth Mask**, and **Predicted Mask**.
""")

# ------------------------
# Paths
# ------------------------
pred_dir = r"C:\Users\adith\spine_stenosis_project\phase2\results\batch_predictions"
images_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"
masks_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks"
dice_csv = os.path.join(pred_dir, "dice_scores.csv")

# ------------------------
# Load Dice Scores
# ------------------------
if os.path.exists(dice_csv):
    df = pd.read_csv(dice_csv)
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
else:
    st.warning("Dice scores CSV not found. Run batch prediction first.")
    df = pd.DataFrame(columns=["image", "dice_score"])

# ------------------------
# Sidebar - Select Image
# ------------------------
st.sidebar.header("Select a Case to Preview")
image_options = df["image"].tolist()
selected_image = st.sidebar.selectbox("Choose MRI image:", options=image_options)

if selected_image:
    # Paths for selected image
    img_path = os.path.join(images_dir, selected_image)
    gt_path = os.path.join(masks_dir, selected_image)
    pred_path = os.path.join(pred_dir, selected_image)

    # Load images
    img = Image.open(img_path) if os.path.exists(img_path) else None
    gt_img = Image.open(gt_path) if os.path.exists(gt_path) else None
    pred_img = Image.open(pred_path) if os.path.exists(pred_path) else None

    # Display Dice score
    dice_row = df[df["image"] == selected_image]
    dice_value = dice_row["dice_score"].values[0] if not dice_row.empty else None
    if dice_value is not None:
        st.success(f"Dice Score: `{dice_value:.4f}`")

    # Display images side by side
    col1, col2, col3 = st.columns(3)
    with col1:
        if img:
            st.image(img, caption="Original MRI", use_container_width=True)
        else:
            st.warning("Original MRI not found.")
    with col2:
        if gt_img:
            st.image(gt_img, caption="Ground Truth Mask", use_container_width=True)
        else:
            st.warning("Ground Truth Mask not found.")
    with col3:
        if pred_img:
            st.image(pred_img, caption="Predicted Mask", use_container_width=True)
        else:
            st.warning("Predicted Mask not found.")

# ------------------------
# Show Dice Score Table
# ------------------------
st.markdown("---")
st.subheader("📋 Dice Scores Table")
st.dataframe(df.sort_values(by="dice_score", ascending=False).reset_index(drop=True))
