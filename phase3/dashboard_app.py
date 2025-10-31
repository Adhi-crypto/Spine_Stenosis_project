import streamlit as st
import base64

# ------------------------
# Page setup
# ------------------------
st.set_page_config(page_title="Spine MRI Segmentation", layout="wide")

# ------------------------
# Function to set background image with overlay
# ------------------------
def set_bg_image(image_path):
    with open(image_path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()
    st.markdown(
        f"""
        <style>
        /* Background with dark overlay */
        .stApp {{
            background: 
                linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* Keep text visible */
        .stApp, .stApp * {{
            color: #ffffff !important;
        }}

        /* Panels */
        .panel {{
            background-color: rgba(0, 0, 0, 0.5);
            padding: 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }}

        /* Buttons */
        .stButton>button {{
            background-color: #1f2937;
            color: white;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: bold;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ------------------------
# Set background
# ------------------------
bg_image_path = r"C:\Users\adith\spine_stenosis_project\assests\ai-generated-spinal-fusion-surgery-with-metal-rods-and-screws-an-x-ray-view-of-the-spine-photo.jpeg"
set_bg_image(bg_image_path)

# ------------------------
# Header
# ------------------------
st.markdown('<div class="panel">', unsafe_allow_html=True)
st.title("🧠 Spine MRI Segmentation Dashboard")
st.markdown("""
A professional dashboard to upload spine MRI slices and view segmentation masks 
predicted using a trained U-Net model.  
Dice scores for evaluation are available for images with ground truth masks.
""")
st.markdown('</div>', unsafe_allow_html=True)

# ------------------------
# Developer info
# ------------------------
st.markdown('<div class="panel">', unsafe_allow_html=True)
st.subheader("👨‍💻 Developer")
st.markdown("""
**Name:** Adhi  
**Role:** B.Tech Artificial Intelligence & Data Science  
**Email:** adithyanshj@gmail.com  
**GitHub:** https://github.com/Adhi-crypto 
""")
st.markdown('</div>', unsafe_allow_html=True)

# ------------------------
# Contact / Website
# ------------------------
st.markdown('<div class="panel">', unsafe_allow_html=True)
st.subheader("🌐 Contact / Project")
st.markdown("""
**Project Repository:** [GitHub - Spine MRI Segmentation](https://github.com/your-github/spine-segmentation)  
**Collaboration:** adithyanshj@gmail.com 
""")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown("© 2025 Adhi | Professional Spine MRI Segmentation Dashboard")
st.markdown('</div>', unsafe_allow_html=True)
