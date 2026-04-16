# 🚨 Fake Job Detection System

Live: https://fake-job-detetctor-wdehz9qmjomd7k3hiwvm72.streamlit.app/



A Machine Learning based web application that detects whether a job posting is **Genuine or Fraudulent** using a **multimodal approach (text + metadata features)**.

---

## 🔍 Overview

Fake job postings are increasing rapidly, leading to:
- 💸 Financial loss
- 🪪 Identity theft
- ❌ Misleading opportunities

Traditional systems rely only on text analysis and fail to detect modern scams.

👉 This project solves the problem using an **AI-powered multimodal system** that combines:
- Textual features (TF-IDF)
- Structural metadata features

---

## ⚙️ Features

- ✅ Detects fake vs genuine job postings
- 📊 Shows prediction probability (confidence)
- 📈 Visual representation (charts)
- 🧠 Uses Logistic Regression & XGBoost
- 💻 Interactive UI using Streamlit
- 📜 Search history tracking

---

## 🏗️ System Architecture

1. Data Collection  
2. Data Preprocessing  
3. Text Feature Extraction (TF-IDF)  
4. Structural Feature Engineering  
5. Feature Fusion  
6. Model Training  
7. Prediction & Evaluation  

---

## 🧠 Technologies Used

- Python 🐍
- Scikit-learn
- XGBoost
- TF-IDF Vectorization
- NumPy / SciPy
- Streamlit (UI)

---

## 📊 Model Performance

- Logistic Regression Accuracy: ~94–97%
- XGBoost Accuracy: ~95–96%

✔ Improved recall for fraud detection using class balancing

---

## 🖥️ UI Preview

- Input job details (title, description, requirements, benefits)
- Get prediction instantly
- View confidence scores
- Check past search history

---

## 🚀 How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/YOUR-USERNAME/fake-job-detector.git
cd fake-job-detector
