import os
import SimpleITK as sitk
import numpy as np
import cv2
from tqdm import tqdm

# ========================
# Folder Configuration
# ========================
INPUT_IMAGE_FOLDER = r'C:\Users\adith\spine_stenosis_project\phase2\dataset\images_raw'
INPUT_MASK_FOLDER = r'C:\Users\adith\spine_stenosis_project\phase2\dataset\masks_raw'
OUTPUT_IMAGE_FOLDER = r'C:\Users\adith\spine_stenosis_project\phase2\dataset\images'
OUTPUT_MASK_FOLDER = r'C:\Users\adith\spine_stenosis_project\phase2\dataset\masks'
TARGET_SIZE = (128, 128)

# ========================
# Helper Functions
# ========================
def load_mha(file_path):
    return sitk.GetArrayFromImage(sitk.ReadImage(file_path))

def normalize(image):
    image = image.astype(np.float32)
    if np.max(image) > 0:
        image /= np.max(image)
    return image

def save_as_png(image, path):
    image = (image * 255).astype(np.uint8)
    cv2.imwrite(path, image)

# ========================
# Preprocessing Logic
# ========================
def preprocess_folder(input_folder, output_folder, target_size, is_mask=False):
    os.makedirs(output_folder, exist_ok=True)
    files = [f for f in os.listdir(input_folder) if f.endswith('.mha')]
    print(f"Found {len(files)} {'mask' if is_mask else 'image'} files in {input_folder}")

    for file in tqdm(files, desc=f"Processing {'Masks' if is_mask else 'Images'}"):
        data = load_mha(os.path.join(input_folder, file))
        print(f"Loaded {file} with shape: {data.shape}")

        for i, slice in enumerate(data):
            resized = cv2.resize(slice, target_size)
            normalized = normalize(resized) if not is_mask else (resized > 0).astype(np.float32)
            save_name = f"{os.path.splitext(file)[0]}_slice_{i}.png"
            save_path = os.path.join(output_folder, save_name)
            save_as_png(normalized, save_path)
            print(f"Saved: {save_path}")

# ========================
# Main Script
# ========================
def main():
    print("\n🚀 Starting preprocessing...")
    preprocess_folder(INPUT_IMAGE_FOLDER, OUTPUT_IMAGE_FOLDER, TARGET_SIZE, is_mask=False)
    preprocess_folder(INPUT_MASK_FOLDER, OUTPUT_MASK_FOLDER, TARGET_SIZE, is_mask=True)
    print("\n✅ Preprocessing completed!")

if __name__ == '__main__':
    main()
