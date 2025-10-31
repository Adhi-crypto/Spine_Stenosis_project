import cv2

path = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images_raw\00000071_t2_slice_96.png"
image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

if image is None:
    print("❌ Failed to load image.")
else:
    print("✅ Image loaded successfully.")
