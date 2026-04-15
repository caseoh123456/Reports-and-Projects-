import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import time
st.set_page_config(page_title="AI PCB Inspector", layout="wide", page_icon="🔍")
st.markdown("""
    <style>
    .scan-container {
        position: relative;
        width: 100%;
        border: 2px solid #333;
        border-radius: 10px;
        overflow: hidden;
        background-color: #000;
    }
    .scan-line {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 5px;
        background: #00FF00;
        box-shadow: 0 0 15px #00FF00;
        animation: scan 2s linear infinite;
        z-index: 10;
    }
    @keyframes scan {
        0% { top: 0%; }
        100% { top: 100%; }
    }
    .stButton>button {
        width: 100%;
        background-color: #00FF00 !important;
        color: black !important;
        font-weight: bold !important;
        border: none;
    }
    </style>
    """, unsafe_allow_html=True)
st.sidebar.title("🛠️ System Control")
st.sidebar.info("Model: YOLOv12s (PCB-Defect)")
st.sidebar.markdown("---")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25)
st.sidebar.write("Adjust sensitivity to filter out weak detections.")
@st.cache_resource
def load_model():
    try:
        return YOLO("best.pt")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None
model = load_model()
st.title("🔍 Automated Optical Inspection (AOI)")
st.write("Upload a PCB image to detect manufacturing defects like shorts, open circuits, or missing holes.")
uploaded_file = st.file_uploader("Choose a PCB image...", type=['jpg', 'jpeg', 'png'])
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input Feed")
        st.image(img, caption="Waiting for Scan...", use_container_width=True)
    with col2:
        st.subheader("Analysis Results")
        if st.button("🚀 RUN DEEP SCAN"):
            if model is None:
                st.error("Model file 'best.pt' not found in the directory!")
            else:
                scan_placeholder = st.empty()
                with scan_placeholder.container():
                    st.markdown('<div class="scan-container"><div class="scan-line"></div>', unsafe_allow_html=True)
                    st.image(img, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.info("AI Model is analyzing trace patterns...")
                    time.sleep(2)
                img_array = np.array(img)
                results = model.predict(img_array, conf=conf_threshold)
                scan_placeholder.empty()
                res_plotted = results[0].plot()
                st.image(res_plotted, caption="Scan Complete", channels="BGR", use_container_width=True)
                num_defects = len(results[0].boxes)
                if num_defects == 0:
                    st.success("✅ Inspection Passed: Board Integrity Confirmed (0 Defects).")
                    st.balloons()
                else:
                    st.error(f"❌ Quality Threshold Not Met: {num_defects} Issues found on this unit.")
                    with st.expander("See Detailed Defect Log"):
                        for box in results[0].boxes:
                            label = model.names[int(box.cls)]
                            conf = float(box.conf)
                            st.write(f"- **{label}** detected with {conf:.2%} confidence")