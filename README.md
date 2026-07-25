# Parkinson's Disease Prediction using Machine Learning

A machine learning project for predicting **Parkinson's Disease** from biomedical voice measurements. The project implements a complete end-to-end machine learning pipeline in a single Python script, including data preprocessing, feature selection, model training, hyperparameter tuning, and model evaluation.

## Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Feature selection
* Handling class imbalance using **SMOTE**
* Machine learning model training
* Hyperparameter tuning
* Performance evaluation
* Model interpretability using **SHAP**

## Tech Stack

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* imbalanced-learn (SMOTE)
* SHAP

## Project Structure

```text
.
├── parkinsons.py
├── parkinsons.data
└── README.md
```

> **Note:** The complete machine learning pipeline—including dataset loading, preprocessing, train-test split, model training, hyperparameter tuning, and evaluation—is implemented in a single Python script.

## Installation

Clone the repository:

```bash
git clone https://github.com/<username>/parkinsons-disease-prediction.git
cd parkinsons-disease-prediction
```

## Usage

Run the project using:

```bash
python parkinsons.py
```

The script will:

* Import required dependencies
* Load the Parkinson's dataset
* Preprocess the data
* Split the dataset into training and testing sets
* Train the machine learning model(s)
* Evaluate performance using standard classification metrics
* Display the results

## Dataset

The project uses the **Parkinson's Disease Dataset** from the UCI Machine Learning Repository, containing biomedical voice measurements collected from healthy individuals and Parkinson's patients.

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC
* Confusion Matrix


