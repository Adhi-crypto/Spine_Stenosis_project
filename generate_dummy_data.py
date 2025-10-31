import os
import numpy as np
import cv2

# Paths
image_dir = 'spine_stenosis_project/data/images'
mask_dir = 'spine_stenosis_project/data/masks'
os.makedirs(image_dir, exist_ok=True)
os.makedirs(mask_dir, exist_ok=True)

# Dummy Dataset Generator (10 images)
for i in range(10):
    # Generate random grayscale "MRI-like" image
    image = np.random.randint(0, 256, (256, 256), dtype=np.uint8)
    
    # Generate synthetic circular "stenosis region" as mask
    mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.circle(mask, 
               center=(np.random.randint(64, 192), np.random.randint(64, 192)), 
               radius=np.random.randint(20, 50), 
               color=255, thickness=-1)
    
    # Save images & masks
    cv2.imwrite(os.path.join(image_dir, f"image_{i}.png"), image)
    cv2.imwrite(os.path.join(mask_dir, f"mask_{i}.png"), mask)

print("Dummy dataset generated successfully!")
