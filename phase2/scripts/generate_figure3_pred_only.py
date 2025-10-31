from PIL import Image
import matplotlib.pyplot as plt

# Only predicted mask file that exists
pred_path = r"C:\Users\adith\spine_stenosis_project\phase2\results\pred_88_t2_slice_111.png"

try:
    pred = Image.open(pred_path).convert("L")

    plt.figure(figsize=(4, 4))
    plt.imshow(pred, cmap='gray')
    plt.title("Predicted Mask Only")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("figure3_pred_only.png", dpi=300)
    print("✅ Figure saved as 'figure3_pred_only.png'")
except Exception as e:
    print("❌ Error loading image:", e)
