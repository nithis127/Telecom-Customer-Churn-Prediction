# 📊 Telecom Customer Churn Prediction

## Overview

An end-to-end machine learning project to predict whether a telecom customer is likely to churn.

The project covers data cleaning, exploratory data analysis, feature preprocessing, model training, evaluation, model interpretation, and deployment.

## 🎯 Objective

Predict customer churn using customer demographics, services, contract details, tenure, and billing information.

**Target:** `Churn` — `Yes` / `No`

## 📁 Dataset

**Source:** Kaggle — Telco Customer Churn

- 7,043 customers
- 21 columns
- Binary classification problem
- Approximately 26.5% of customers churned

## 🧹 Data Preparation

- Converted `TotalCharges` from text to numeric
- Handled missing values
- Removed `customerID` from model features
- Standardized numerical features using `StandardScaler`
- Encoded categorical features using `OneHotEncoder`
- Used an 80/20 stratified train-test split

## 📈 Key EDA Findings

- Month-to-month contracts had the highest churn rate: **42.7%**
- Customers with 0–12 months of tenure had the highest churn rate: **47.4%**
- Fiber-optic customers had a churn rate of **41.9%**
- Electronic-check customers had a churn rate of **45.3%**

## 🤖 Models

Three models were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

### Results

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 🥇 **Logistic Regression** | **81%** | **0.66** | **0.56** | **0.61** | **0.8422** |
| Random Forest | 78% | 0.62 | 0.47 | 0.54 | 0.8227 |
| XGBoost | 80% | 0.66 | 0.52 | 0.58 | 0.8408 |

## 🏆 Final Model

**Logistic Regression** was selected as the final model based on its overall performance.

- **Accuracy:** 81%
- **Churn Precision:** 66%
- **Churn Recall:** 56%
- **Churn F1-score:** 61%
- **ROC-AUC:** 0.8422

The strongest model associations included contract type, tenure, internet service, and payment method.

## 💾 Saved Model

The complete preprocessing and final Logistic Regression pipeline is saved at:

```text
models/logistic_regression_churn_pipeline.joblib
```

## 🚀 Streamlit Deployment

The trained model is connected to a Streamlit web application.

The app allows users to enter customer details and returns:

- Churn / No Churn prediction
- Churn probability

Run the application locally with:

```bash
streamlit run app.py
```

## 📂 Project Structure

```text
Telecom_Customer_Churn_Prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   └── logistic_regression_churn_pipeline.joblib
├── notebooks/
│   └── telecom_churn_analysis.ipynb
├── reports/
│   └── figures/
├── app.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 🛠️ Tech Stack

- Python 3.10
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Jupyter Notebook

## ⚙️ Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

```text
notebooks/telecom_churn_analysis.ipynb
```

Or start the Streamlit application:

```bash
streamlit run app.py
```

## ⚠️ Limitations

- The dataset represents a particular telecom customer population and may not generalize to every provider.
- The model identifies patterns associated with churn, not causal relationships.
- The final model detects around 56% of actual churned customers, so some churners are still missed.
- Further threshold tuning and model optimization could improve churn recall.

## 🔮 Possible Improvements

- Hyperparameter tuning
- Cross-validation
- Prediction-threshold tuning
- Class-imbalance optimization
- Feature selection
- SHAP-based explainability
- Model monitoring on new customer data

## ✅ Conclusion

This project demonstrates a complete machine learning workflow for telecom customer churn prediction, from raw data to a reusable prediction pipeline and Streamlit application.

After comparing three classification models, **Logistic Regression** achieved the best overall result with **81% accuracy** and a **0.8422 ROC-AUC**.

The final model is saved as a reusable pipeline and can be used through the Streamlit application for customer churn predictions.
