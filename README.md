# 🩺 Multiple Disease Prediction System

A Machine Learning based web application that predicts the likelihood of:

* Liver Disease
* Chronic Kidney Disease
* Parkinson’s Disease

The system uses trained ML models and provides predictions through an interactive **Streamlit web interface**.

---

# 📌 Project Description

Early detection of diseases helps doctors and patients take faster medical decisions.
This project applies **machine learning algorithms** to medical datasets to predict diseases using patient health parameters.

Users can enter medical values and get an instant prediction.

---

# 🚀 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Streamlit
* Pickle

---

# 📂 Project Structure

```
Multiple-Disease-Prediction
│
├── app.py
├── liver_model.pkl
├── kidney_model.pkl
├── parkinson_model.pkl
│
├── Liver_cleaned_data.csv
├── Kidney_cleaned_data.csv
├── Parkinsion_cleaned_data.csv
│
└── README.md
```

---

# ⚙️ Machine Learning Workflow

### 1. Data Collection

Datasets used in the project:

• Indian Liver Patient Dataset
• Chronic Kidney Disease Dataset
• Parkinson’s Disease Dataset

---

### 2. Data Preprocessing

* Handling missing values
* Removing duplicates
* Encoding categorical variables
* Feature selection
* Data balancing using RandomOverSampler

---

### 3. Model Training

The following models were used:

* Logistic Regression
* Random Forest Classifier

---

### 4. Model Evaluation

Models were evaluated using:

* Accuracy Score
* Confusion Matrix
* ROC Curve

---

# 💻 Web Application

The application is built using **Streamlit** and allows users to:

1. Select a disease
2. Enter medical parameters
3. Get instant prediction results

---

# 🧠 Diseases Predicted

### 🫁 Liver Disease

Uses liver test values to detect possible liver disease.

### 🧪 Chronic Kidney Disease

Uses blood test and clinical data to detect CKD.

### 🧠 Parkinson’s Disease

Uses voice measurement attributes to detect Parkinson’s disease.

---

# ▶️ How to Run the Project

### 1. Install Required Libraries

```
pip install pandas numpy scikit-learn matplotlib seaborn streamlit
```

---

### 2. Run the Application

```
streamlit run app.py
```

---

### 3. Open in Browser

```
http://localhost:8501
```

---

# 🎯 Features

✔ Multiple disease prediction in one system
✔ Machine learning models
✔ Data preprocessing and balancing
✔ Interactive web interface
✔ Real-time predictions

---

# 🔮 Future Improvements

* Deploy the app online
* Improve UI design
* Add more diseases
* Integrate hospital datasets
* Add deep learning models

---
