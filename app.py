import streamlit as st
import uuid
import os
from io import BytesIO
from predict import predict_image

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from PIL import Image

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

# ---------------- Session State ----------------
if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False
    st.session_state.result = None
    st.session_state.temp_image = None

# ---------------- PDF Generator ----------------
def generate_pdf(image_path, label, tumor_type, confidence):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # ===== Title =====
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(width / 2, height - 50, "Brain Tumor Detection Report")

    # ===== Description =====
    c.setFont("Helvetica", 11)
    c.drawCentredString(
    width / 2,
    height - 80,
    "This system analyzes Brain MRI images using a CNN model")


    c.drawCentredString(
    width / 2,
    height - 95,
    "to detect the presence of brain tumors and estimate prediction confidence.")



    c.line(50, height - 100, width - 50, height - 100)

    # ===== Prediction Summary =====
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 130, "Prediction Summary")

    c.setFont("Helvetica", 12)
    c.drawString(70, height - 155, f"Status        : {label}")
    c.drawString(70, height - 175, f"Confidence    : {confidence}%")

    if tumor_type:
        c.drawString(70, height - 195, f"Tumor Type : {tumor_type}")

    # ===== MRI Image Preview =====
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 230, "MRI Scan Preview")

    # Fixed frame
    frame_width = 5.5 * inch
    frame_height = 5.5 * inch
    frame_x = (width - frame_width) / 2
    frame_top_y = height - 260
    frame_y = frame_top_y - frame_height

    # Draw frame
    c.rect(frame_x, frame_y, frame_width, frame_height)

    # Load image and scale properly
    img = Image.open(image_path)
    img_w, img_h = img.size
    img_ratio = img_w / img_h
    frame_ratio = frame_width / frame_height

    if img_ratio > frame_ratio:
        draw_width = frame_width
        draw_height = frame_width / img_ratio
    else:
        draw_height = frame_height
        draw_width = frame_height * img_ratio

    img_x = frame_x + (frame_width - draw_width) / 2
    img_y = frame_y + (frame_height - draw_height) / 2

    c.drawImage(
        image_path,
        img_x,
        img_y,
        width=draw_width,
        height=draw_height,
        preserveAspectRatio=True
    )

    # ===== Interpretation =====
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, frame_y - 30, "Interpretation")

    c.setFont("Helvetica", 11)
    if label == "Tumor":
        c.drawString(
            50,
            frame_y - 50,
            "The model indicates a high likelihood of a brain tumor based on MRI analysis."
        )
    else:
        c.drawString(
            50,
            frame_y - 50,
            "The MRI scan appears normal based on the model analysis."
        )

    # ===== Disclaimer =====
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, frame_y - 90, "Disclaimer")

    c.setFont("Helvetica", 10)
    c.drawString(
        50,
        frame_y - 110,
        "This report is generated strictly for academic and research purposes only."
    )
    c.drawString(
        50,
        frame_y - 125,
        "It must not be used for real medical diagnosis or clinical decision-making."
    )

    # ===== Footer =====
    c.line(50, 58, width - 50, 58)
    c.setFont("Helvetica", 9)
    c.drawCentredString(
        width / 2,
        40,
        "© 2025 · Brain Tumor Detection System · Developed by Monisha Sharma"
    )

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

# ---------------- Sidebar ----------------
st.sidebar.title("🧠 Brain Tumor Detection")
st.sidebar.markdown(
    """
    **Domain:** Medical Image Analysis  
    **Model:** CNN-based Classifier  
    **Input:** Brain MRI Image  
    """
)

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold (%)", 50, 100, 80
)

# ---------------- Main UI ----------------
st.title("🧠 Brain Tumor Detection System")

# ===== Short Description (UI) =====
st.markdown(
    "*This system analyzes **Brain MRI images** using a deep learning–based model "
    "to detect the presence of brain tumors and estimate prediction confidence.*"
)

uploaded_file = st.file_uploader(
    "Upload Brain MRI Image", type=["jpg", "jpeg", "png"]
)

# ===== Educational Disclaimer (AFTER UPLOAD SECTION) =====
st.info(
    "ℹ️ **Educational Purpose Only**  \n"
    "This tool is designed for learning and research purposes only. "
    "For medical concerns or diagnosis, please consult a qualified doctor."
)

# ---------------- Prediction ----------------
if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict Tumor"):
        temp_filename = f"temp_{uuid.uuid4().hex}.jpg"
        with open(temp_filename, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Analyzing image..."):
            result = predict_image(temp_filename)

        st.session_state.prediction_done = True
        st.session_state.result = result
        st.session_state.temp_image = temp_filename

# ---------------- Result + PDF ----------------
if st.session_state.prediction_done:
    result = st.session_state.result
    temp_filename = st.session_state.temp_image

    label = result["label"]
    tumor_type = result["type"]
    confidence = int(result["confidence"] * 100)

    st.markdown("---")
    st.subheader("🧾 Prediction Result")

    st.progress(confidence)
    st.write(f"**Confidence:** {confidence}%")

    if label == "Tumor" and confidence >= confidence_threshold:
        st.error("⚠️ Tumor Detected")
        st.write(f"**Tumor Type:** {tumor_type}")
    elif label == "Tumor":
        st.warning("⚠️ Prediction Uncertain")
    else:
        st.success("✅ No Tumor Detected")

    # ===== PDF Button =====
    st.markdown("### 📄 Download Report")

    pdf_buffer = generate_pdf(
        temp_filename,
        label,
        tumor_type,
        confidence
    )

    st.download_button(
        label="Download PDF Report",
        data=pdf_buffer,
        file_name="Brain_Tumor_Detection_Report.pdf",
        mime="application/pdf"
    )

    if st.button("🔁 Clear Result"):
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        st.session_state.prediction_done = False

# ---------------- Footer ----------------
st.markdown(
    """
    <style>
    footer {display: none;}
    header {display: none;}

    .block-container {
        padding-bottom: 120px;
    }

    .fixed-footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        height: 60px;
        background-color: #0e1117;
        color: #9ca3af;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        border-top: 1px solid #1f2937;
        z-index: 9999;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="fixed-footer">
        © 2025 · Brain Tumor Detection System · Developed by Monisha Sharma
    </div>
    """,
    unsafe_allow_html=True
)
