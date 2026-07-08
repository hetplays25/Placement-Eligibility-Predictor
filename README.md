# 🚀 Placement Eligibility Predictor

A Machine Learning powered web application that predicts a student's placement readiness based on academic performance, aptitude scores, work experience, and career profile indicators.

Built using **Python, Flask, Scikit-Learn, HTML, and CSS**, this project helps assess whether a candidate is likely to secure campus placement opportunities.

---

## 📌 Problem Statement

Many students are uncertain about their placement readiness. Recruiters evaluate candidates using multiple factors such as academic performance, aptitude, work experience, and specialization. Manual assessment can be subjective and inconsistent.

This project leverages Machine Learning to provide a data-driven prediction of placement eligibility and readiness.

---

## 🎯 Objectives

- Predict whether a student is likely to get placed.
- Analyze academic and professional attributes.
- Provide a placement readiness score.
- Offer an intuitive and modern web-based interface.
- Demonstrate the practical application of Machine Learning in education and career planning.

---

## 🧠 Machine Learning Pipeline

### Dataset
Campus Placement Prediction Dataset from Kaggle:

https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement

### Data Preprocessing

- Removed unnecessary columns (`salary`)
- Handled categorical variables using One-Hot Encoding
- Split data into training and testing datasets
- Feature engineering and transformation

### Model Used

**Random Forest Classifier**

Why Random Forest?

- High accuracy
- Handles mixed data types effectively
- Resistant to overfitting
- Interpretable feature importance

---

## 📊 Model Performance

| Metric | Score |
|----------|----------|
| Test Accuracy | **88.37%** |
| Cross Validation Accuracy | **83.72%** |
| Precision | **89%** |
| Recall | **97%** |
| F1 Score | **92%** |

---

## 🔥 Key Features

✅ Placement Prediction

✅ Placement Readiness Score (%)

✅ Responsive Glassmorphism UI

✅ Academic Performance Analysis

✅ Work Experience Evaluation

✅ Career Track Selection

✅ Real-Time Predictions

---

## 🛠️ Tech Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-Learn

### Backend

- Flask

### Frontend

- HTML5
- CSS3
- JavaScript

### Deployment

- Render

### Version Control

- Git
- GitHub

---

## 📂 Project Structure

```bash
placement-predictor/
│
├── app.py
├── train_model.py
├── model.pkl
├── feature_columns.pkl
├── requirements.txt
├── Procfile
│
├── dataset/
│   └── Placement_Data_Full_Class.csv
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
└── feature_importance.png
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/hetplays25/Placement-Eligibility-Predictor.git
```

Navigate into the project:

```bash
cd Placement-Eligibility-Predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## 📈 Input Parameters

The prediction model considers:

- Gender
- SSC Percentage
- SSC Board
- HSC Percentage
- HSC Board
- HSC Stream
- Degree Percentage
- Degree Type
- Work Experience
- Aptitude Score
- Career Track
- MBA Percentage

---

## 📊 Feature Importance

The Random Forest model identified the following as the most influential factors:

1. SSC Percentage
2. Degree Percentage
3. HSC Percentage
4. MBA Percentage
5. Aptitude Score
6. Work Experience

These factors significantly impact placement outcomes.

---

## 📸 Screenshots

### Home Page
(Add Screenshot Here)

### Placement Likely Result
(Add Screenshot Here)

### Placement Unlikely Result
(Add Screenshot Here)

### Feature Importance Graph
(Add Screenshot Here)

---

## 🔮 Future Enhancements

- Resume Analysis Integration
- Interview Readiness Assessment
- Skill Gap Detection
- Placement Probability Dashboard
- Job Recommendation Engine
- AI-Powered Career Guidance
- Student Analytics Portal

---

## 👨‍💻 Author

**Het Patel**

B.Tech Computer Science Engineering  
Manipal University Jaipur

---

## 📜 License

This project is developed for educational and academic purposes.

---

## Live Demo

https://placement-eligibility-predictor.onrender.com

---

## ⭐ If you found this project useful, consider giving it a star.
