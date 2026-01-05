# 🧠 Brain Tumor Detection System using Deep Learning

A deep learning–based **Brain Tumor Detection System** that analyzes MRI images to identify the presence of brain tumors and classify their type.  
This project is developed for **academic and research purposes** using **Convolutional Neural Networks (CNNs)** and includes an interactive **Streamlit web interface** with PDF report generation.

---

## 📌 Project Overview

Brain tumors are a serious medical condition that require accurate and early diagnosis.  
This project uses **Computer Vision** and **Deep Learning** techniques to analyze brain MRI images and predict:

- Whether a tumor is present or not  
- The type of tumor (if detected)  
- Prediction confidence score  

The system provides results through a **user‑friendly web application** and allows users to download a detailed **PDF medical-style report**.

---

## 🧪 Tumor Classes

The model is trained to classify MRI images into **four categories**:

- **Glioma**
- **Meningioma**
- **Pituitary Tumor**
- **No Tumor**

---

## 🛠️ Tech Stack

- **Python**
- **TensorFlow / Keras**
- **OpenCV**
- **NumPy**
- **Scikit-learn**
- **Streamlit**
- **ReportLab (PDF generation)**

---

## 📂 Project Structure

Brain_Tumour/
│
├── app.py # Streamlit web application
├── predict.py # Model inference logic
├── train.py # CNN training script
├── model/
│ └── cnn_model.h5 # Trained CNN model (not uploaded to GitHub)
├── Dataset/ # MRI image dataset
│ ├── glioma/
│ ├── meningioma/
│ ├── pituitary/
│ └── notumor/
├── requirements.txt
└── README.md


---

## ⚙️ Model Architecture

The CNN model consists of:

- Convolutional layers for feature extraction  
- MaxPooling layers for dimensionality reduction  
- Fully connected dense layers  
- Softmax output layer for multi‑class classification  

Loss Function: `categorical_crossentropy`  
Optimizer: `Adam`

---

## 🚀 How to Run the Project

### 1️⃣ Create Virtual Environment
```bash
python -m venv brain_env
brain_env\Scripts\activate
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Train the Model (Optional)
python train.py
4️⃣ Run the Web App
streamlit run app.py
🖥️ Web Application Features
Upload MRI image (JPG / PNG)

Real‑time tumor prediction

Confidence score visualization

Tumor type classification

Downloadable PDF medical report

Clean and professional UI

📄 PDF Report Includes
Prediction summary

Tumor status and confidence

MRI scan preview

Interpretation section

Academic disclaimer

⚠️ Disclaimer
This project is developed strictly for educational and research purposes.
It must not be used for real medical diagnosis or treatment decisions.
Always consult qualified medical professionals for clinical diagnosis.


👩‍💻 Developed By
Monisha Sharma
Final Year Project – Brain Tumor Detection using Deep Learning

⭐ Acknowledgements
Kaggle MRI Brain Tumor Dataset

TensorFlow & Keras Documentation

Streamlit Community

📌 License
This project is licensed for academic use only.

---

If you want, I can also:
- Write a **resume‑ready project description**
- Add **screenshots section** to README
- Create a **professional `requirements.txt`**
- Improve README for **placements / internships**

Just tell me 😊
