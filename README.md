# Telecom Customer Churn Prediction

## 📌 Project Overview

The **Telecom Customer Churn Prediction** project uses Machine Learning to predict whether a telecom customer is likely to **stay with the company** or **leave the service (churn)** based on customer demographics, subscription details, and billing information.

This project helps telecom companies identify customers who are at risk of leaving so they can take proactive steps to improve customer retention.

---

## 🚀 Features

* Data preprocessing and cleaning
* Handling missing values
* Label encoding of categorical features
* Feature scaling using StandardScaler
* Customer churn prediction using Random Forest Classifier
* Interactive web application built with Streamlit
* Model persistence using Joblib (`model.pkl`, `scaler.pkl`, `encoders.pkl`)

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Streamlit

---

## 📂 Project Structure

```text
Telecom_Customer_Churn/
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── main.py
├── app.py
├── requirements.txt
├── model.pkl
├── scaler.pkl
├── encoders.pkl
├── output1.png
├── output2.png
└── README.md
```

---

## 📊 Dataset

This project uses the **IBM Telco Customer Churn Dataset**, which contains customer demographics, account information, subscribed services, and churn status.

Dataset Link:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

---

## 🎯 Problem Statement

The objective is to predict whether a customer will:

* **Stay** with the telecom company
* **Churn** (leave the telecom company)

The prediction enables businesses to reduce customer loss through targeted retention strategies.

---

## 📋 Input Features

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies
* Contract
* Paperless Billing
* Payment Method
* Monthly Charges
* Total Charges

---

## 🤖 Machine Learning Algorithm

* Random Forest Classifier

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Telecom_Customer_Churn.git
cd Telecom_Customer_Churn
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python main.py
```

This creates the following files:

* model.pkl
* scaler.pkl
* encoders.pkl

---

## ▶️ Run the Streamlit Application

```bash
python -m streamlit run app.py
```

---

## 📈 Model Performance

* Algorithm: Random Forest Classifier
* Classification Type: Binary Classification
* Accuracy: Approximately **80%** (may vary depending on train-test split)

---

## 📸 Sample Prediction

### Customer Likely to Stay

| Feature         | Value    |
| --------------- | -------- |
| Gender          | Female   |
| Senior Citizen  | 0        |
| Partner         | Yes      |
| Dependents      | No       |
| Tenure          | 60       |
| Contract        | Two year |
| Monthly Charges | 60.50    |
| Total Charges   | 3630.00  |

**Prediction**

```
Customer is likely to Stay ✅
```

---

### Customer Likely to Churn

| Feature         | Value          |
| --------------- | -------------- |
| Gender          | Male           |
| Senior Citizen  | 1              |
| Partner         | No             |
| Dependents      | No             |
| Tenure          | 2              |
| Contract        | Month-to-month |
| Monthly Charges | 99.50          |
| Total Charges   | 199.00         |

**Prediction**

```
Customer is likely to Churn ❌
```

---

## 💡 Future Improvements

* Improve model accuracy using XGBoost or LightGBM.
* Perform hyperparameter tuning with GridSearchCV.
* Handle class imbalance using SMOTE.
* Deploy the application on Streamlit Community Cloud.
* Add feature importance visualization and customer risk analysis.

---

## 📚 Learning Outcomes

Through this project, you will learn:

* Data preprocessing techniques
* Handling categorical variables
* Feature scaling
* Classification algorithms
* Model evaluation
* Model deployment using Streamlit

---


