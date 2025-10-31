import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------
# Page Setup
# ------------------------
st.set_page_config(page_title="Model Accuracy Graph", layout="wide")
st.title("📈 Model Accuracy Graph")
st.markdown("""
Visualize the performance of the U-Net model on the Spine MRI dataset using **Dice scores** for each test case.
""")

# ------------------------
# Paths
# ------------------------
pred_dir = r"C:\Users\adith\spine_stenosis_project\phase2\results\batch_predictions"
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

if not df.empty:
    # ------------------------
    # Plot Dice scores (Accuracy) as a line graph
    # ------------------------
    st.subheader("Dice Scores per Image")
    df_sorted = df.sort_values(by="dice_score", ascending=True).reset_index(drop=True)
    
    plt.figure(figsize=(12, 5))
    sns.set_style("whitegrid")
    sns.lineplot(data=df_sorted, x=df_sorted.index, y="dice_score", marker="o", color="#1f77b4")
    plt.xlabel("Image Index")
    plt.ylabel("Dice Score (Accuracy)")
    plt.title("U-Net Model Dice Scores on Spine MRI Test Set")
    plt.ylim(0, 1)
    
    st.pyplot(plt)
    
    # ------------------------
    # Show summary statistics
    # ------------------------
    st.subheader("Summary Statistics")
    st.write(df["dice_score"].describe())
    
    # ------------------------
    # Histogram of Dice Scores
    # ------------------------
    st.subheader("Distribution of Dice Scores")
    plt.figure(figsize=(10, 4))
    sns.histplot(df["dice_score"], bins=20, kde=True, color="#ff7f0e")
    plt.xlabel("Dice Score")
    plt.ylabel("Number of Images")
    plt.title("Histogram of Dice Scores")
    plt.xlim(0, 1)
    st.pyplot(plt)
else:
    st.info("No Dice scores available yet. Run batch prediction first.")
