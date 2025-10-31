# 🧠 Spine Stenosis Detection and Segmentation using Machine Learning

## 📋 Project Overview
This project focuses on the **automatic detection and segmentation of spinal stenosis** (narrowing of the spinal canal) from **MRI images** using a **deep learning U-Net model**.  
It identifies and segments the spinal canal area, helping in the early diagnosis of spinal stenosis.  
The final model and results are integrated into an **interactive Streamlit dashboard** for visualization.

---

## 🏗️ Project Phases

### 🔹 Phase 1: Dataset Setup
- **Dataset Used:** SPIDER (Spinal Pathology Image Dataset)
- Organized MRI images and segmentation masks.
- Created structured folders for preprocessing and training.

phase2/dataset/
├── images_raw/
├── masks_raw/
└── processed/
---

### 🔹 Phase 2: Preprocessing and Model Training

#### 🧰 Preprocessing
- Normalized MRI intensity values.
- Resized all images and masks to 256×256.
- Split data into **train / validation / test** sets.
- Saved processed outputs in `dataset/processed/`.

#### 🧩 Model Architecture: U-Net
- Encoder–decoder architecture with skip connections.
- Framework: **PyTorch**
- Optimizer: **Adam**
- Loss Function: **Binary Cross-Entropy + Dice Loss**
- Trained for **10 epochs** using GPU acceleration (CUDA).

#### 📁 Key Scripts
| Script | Description |
|--------|--------------|
| `preprocessing.py` | Handles normalization, resizing, and dataset prep |
| `train_unet.py` | Trains the U-Net model |
| `test_real_model.py` | Tests the trained model on an MRI image |
| `batch_test.py` | Performs batch testing and computes Dice scores |

#### 📈 Training Summary
| Metric | Value |
|--------|--------|
| Average Loss | 0.4365 |
| Dice Coefficient (avg.) | 0.53 – 0.77 |

**Model Saved As:**  
`phase2/models/unet_phase2.pth`

phase2/results/batch_predictions/
phase2/results/dice_scores.csv
---

### 🔹 Phase 3: Post-Training Workflow and Dashboard

#### ⚙️ Batch Evaluation
- Automated Dice score calculation for the full test dataset.
- Saved predictions and scores to:

- Visualized Dice score histogram and sample comparisons.

#### 💻 Streamlit Dashboard
A professional, dark-themed interface for interacting with the model results.

##### 📂 Folder Layout

phase3/
├── app.py
├── pages/
│ ├── 1_Upload_&_Predict.py
│ ├── 2_Random_Demo.py
│ ├── 3_Results.py
│ └── 4_About.py
└── assets/


##### 🌙 Dashboard Features
- **Home:** Project overview.
- **Upload & Predict:** Upload MRI and view segmentation mask.
- **Random Demo:** Run segmentation on a random dataset sample.
- **Results Page:** View Dice score table and histogram.
- **About Page:** Displays model and developer information.

---

## 🧪 Model Evaluation
| Metric | Description | Value |
|--------|--------------|-------|
| **Loss (avg)** | Final training loss | 0.4365 |
| **Dice Coefficient** | Overlap between prediction and mask | 0.53–0.77 |
| **Inference Time** | Per image (GPU) | < 2 seconds |

**Interpretation:**  
The U-Net model effectively segments spinal canal regions, offering reliable assistance for medical diagnosis and analysis.

---

## 📚 Literature Review
The literature survey covered **10 major research papers (2018–2025)** on spinal stenosis segmentation and detection.  
The most relevant references used in the project are:

1. **Ghobrial & Roth (2025)** – *arXiv*  
2. **Tumko et al. (2024)** – *European Spine Journal*

These studies inspired the development of this segmentation-based approach using deep learning.

---

## 🧠 Research Gap Summary
Existing works highlight challenges in spine segmentation due to:
- Lack of open, annotated MRI datasets.
- Poor generalization of 2D segmentation models.
- Limited visualization tools for research validation.

**This project bridges the gap** by:
- Using the real SPIDER dataset.  
- Implementing a robust U-Net segmentation model.  
- Integrating an intuitive Streamlit dashboard for results visualization.

---

## 🚀 How to Run the Project

### 1️⃣ Clone Repository
```bash
git clone https://github.com/Adhi-XXXX/spine-stenosis-segmentation.git
cd spine-stenosis-segmentation

2️⃣ Install Dependencies

pip install -r requirements.txt

3️⃣ Train Model (Optional)

python phase2/train_unet.py

4️⃣ Test Trained Model

python phase2/test_real_model.py

5️⃣ Launch Streamlit Dashboard

cd phase3
streamlit run app.py

📂 Final Folder Structure

spine_stenosis_project/
├── phase1/
├── phase2/
│   ├── dataset/
│   ├── models/
│   ├── results/
│   ├── preprocessing.py
│   ├── train_unet.py
│   ├── test_real_model.py
│   └── batch_test.py
├── phase3/
│   ├── app.py
│   ├── pages/
│   └── assets/
└── README.md

🧮 Tools and Technologies
 
 | Component       | Tool                        |
| --------------- | --------------------------- |
| Language        | Python                      |
| Deep Learning   | PyTorch                     |
| Data Processing | NumPy, OpenCV               |
| Visualization   | Matplotlib                  |
| Web Interface   | Streamlit                   |
| Dataset         | SPIDER (MRI images & masks) |
| Metric          | Dice Similarity Coefficient |
| Loss Function   | BCE + Dice Loss             |
| Optimizer       | Adam                        |


📊 Sample Results

| Image                           | Ground Truth                | Predicted Mask                  |
| ------------------------------- | --------------------------- | ------------------------------- |
| ![MRI](assets/sample_input.png) | ![GT](assets/sample_gt.png) | ![Pred](assets/sample_pred.png) |


📈 Future Enhancements

Implement U-Net++ or Attention U-Net.

Introduce classification for stenosis severity (mild/moderate/severe).

Extend to 3D MRI segmentation.

Deploy dashboard on Streamlit Cloud or Hugging Face Spaces.

Improve generalization with data augmentation and longer training.

👨‍💻 Developer

Adhi
B.Tech Artificial Intelligence and Data Science
Focused on AI-driven medical image analysis and deep learning research.

🩺 Acknowledgements

SPIDER Dataset Contributors

U-Net open-source research community

Streamlit framework contributors


---

### ✅ What You Can Do Next
1. Save this content as `README.md` in your project root (`spine_stenosis_project/`).
2. Add your screenshots to:

phase3/assets/sample_input.png
phase3/assets/sample_gt.png
phase3/assets/sample_pred.png

3. Open the file preview in VS Code (`Ctrl + Shift + V`) or check it on GitHub.

---

Would you like me to generate a **`requirements.txt`** file next — listing every Python dependency used (PyTorch, Streamlit, etc.) — so your README and setup are complete?


## 📊 Streamlit Dashboard
![Dashboard](assets/dashboard.png)

## 🧮 Dice Score Table
![Dice Score Table](assets/dice_score_table.png)

## 🧠 Predicted Segmentation Result
![Predicted Mask](assets/predicted.png)


