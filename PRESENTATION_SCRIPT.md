# Presentation guide (about 7–8 minutes)

## 1. Introduction (45 seconds)
Hello, my project is Flipkart Customer Satisfaction Prediction using Machine Learning. The aim is to study customer-support survey records and estimate whether a customer may be dissatisfied after an interaction.

## 2. Dataset (1 minute)
The supplied dataset contains 85,907 records and 20 columns. It includes the support channel, issue category, timestamps, product information, agent tenure, shift and CSAT score. Some fields have missing values, so the notebook checks missingness before preprocessing.

## 3. Problem definition (45 seconds)
I converted the original five-point CSAT score into a binary target. Scores 1, 2 and 3 are treated as dissatisfied, while scores 4 and 5 are treated as satisfied. This makes the task a binary classification problem.

## 4. Data preparation and EDA (1.5 minutes)
I inspected data types, missing values and the target distribution. I engineered response time in minutes, the hour and weekday of the reported issue, and the log of item price. I excluded identifiers and post-survey fields to reduce leakage. The EDA charts compare satisfaction across channels and issue sub-categories.

## 5. Model building (1.5 minutes)
I split the data into training and testing sets using stratification. Numeric missing values are imputed and scaled. Categorical values are imputed and one-hot encoded. All preprocessing is inside a scikit-learn pipeline, so it is fitted only on training data. I compare a dummy baseline, Logistic Regression, Random Forest and Extra Trees.

## 6. Evaluation (1 minute)
I compare models using precision, recall, F1, ROC-AUC and PR-AUC. I also show the confusion matrix and ROC and precision-recall curves. PR-AUC and recall are important because the dissatisfied class is smaller than the satisfied class. I report the actual metrics produced by my notebook run.

## 7. Application and conclusion (1 minute)
The notebook saves the selected pipeline. The optional Streamlit interface accepts support-interaction details and displays the model's estimated dissatisfaction probability. This is only an estimate and should support human review, not replace it. In conclusion, the project demonstrates a complete data-science workflow from raw data to model evaluation and a small user interface.

## Before recording
- Run every notebook cell successfully.
- Open the EDA and evaluation charts during the explanation.
- Read the actual metric values from the final notebook output.
- Do not claim the model guarantees future customer satisfaction.
