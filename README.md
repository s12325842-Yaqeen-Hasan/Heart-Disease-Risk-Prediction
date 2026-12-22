# Heart Disease Risk Prediction Using Machine Learning

## Project Overview
This project is a Machine Learning Decision Support System that predicts ten-year coronary heart disease risk using the Framingham dataset.

It was developed as a semester project for the Data Mining and Machine Learning course.

## Dataset
- Dataset: Framingham Heart Study
- Number of records: 4,240
- Number of features: 15
- Target variable: `TenYearCHD`
- Problem type: Binary Classification

## Machine Learning Models
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Gaussian Naive Bayes
- Soft Voting Ensemble
- KNN implemented from scratch using NumPy

## Project Methodology
- Exploratory Data Analysis
- Data Preprocessing
- Missing Value Handling
- Feature Scaling
- Feature Selection
- Cross-Validation
- Hyperparameter Tuning
- Overfitting and Underfitting Analysis
- Model Evaluation
- Robustness Testing

## Final Model Results

The selected model is tuned Logistic Regression.

| Metric | Result |
|---|---|
| Accuracy | 67.33% |
| Precision | 25.66% |
| Recall | 60.47% |
| F1-score | 36.03% |
| ROC-AUC | 70.00% |

## Application
The application was developed using Streamlit to evaluate example records using the trained machine learning model.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- Google Colab

## Team Members
- Amr Mahmoud Fadda
- Yaqeen Sofian Hasan

## Supervisor
Dr. Bashar Tahayna

## Reference
[Heart Disease Prediction Using Logistic Regression - GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/ml-heart-disease-prediction-using-logistic-regression/)

## Disclaimer
This project is developed for educational purposes only and is not intended for medical diagnosis.
