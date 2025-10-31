import pandas as pd
import matplotlib.pyplot as plt

# ------------------- Paths ------------------- #
dice_csv_path = r"C:\Users\adith\spine_stenosis_project\phase2\results\dice_scores.csv"

# ------------------- Load Dice Scores ------------------- #
df = pd.read_csv(dice_csv_path)

# ------------------- Plot Histogram ------------------- #
plt.figure(figsize=(10,6))
plt.hist(df['Dice_Score'], bins=50, color='skyblue', edgecolor='black')
plt.xlabel('Dice Score')
plt.ylabel('Number of Images')
plt.title('Distribution of Dice Scores for Test Images')
plt.grid(True)
plt.show()

# ------------------- Print Average Dice ------------------- #
print(f"Average Dice Score: {df['Dice_Score'].mean():.4f}")
