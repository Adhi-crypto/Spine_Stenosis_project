import os
import cv2
import matplotlib.pyplot as plt
import random

# Paths to processed folders
images_path = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"

masks_path = "../dataset/masks"

print("✅ Script started...")

# Get list of PNG files
image_files = sorted([f for f in os.listdir(images_path) if f.endswith('.png')])
mask_files = sorted([f for f in os.listdir(masks_path) if f.endswith('.png')])

print(f"📁 Found {len(image_files)} images and {len(mask_files)} masks.")

if len(image_files) == 0 or len(mask_files) == 0:
    print("⚠️ No PNG files found. Check folders.")
    exit()

# Random selection
random_index = random.randint(0, min(len(image_files), len(mask_files)) - 1)
image_file = image_files[random_index]
mask_file = mask_files[random_index]

print(f"📸 Showing: {image_file} and {mask_file}")

# Load grayscale images
image = cv2.imread(os.path.join(images_path, image_file), cv2.IMREAD_GRAYSCALE)
mask = cv2.imread(os.path.join(masks_path, mask_file), cv2.IMREAD_GRAYSCALE)

# Show images side by side
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title(f"Image: {image_file}")
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f"Mask: {mask_file}")
plt.imshow(mask, cmap='gray')
plt.axis('off')

plt.tight_layout()
print("📊 Displaying image and mask...")
plt.show()
