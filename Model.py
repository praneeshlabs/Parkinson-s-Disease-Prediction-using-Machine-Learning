# Importing Dependencies
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, f1_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset insertion
parkinsons_data = pd.read_csv('parkinsons_data.csv')  # Replace with your path

# EDA: 
parkinsons_data.shape
parkinsons_data.head()
parkinsons_data.columns
parkinsons_data.isnull().sum()
parkinsons_data.info()
parkinsons_data.describe()
parkinsons_data['status'].value_counts()

# Distribution of the target variable 'status'
sns.countplot(x='status', data=parkinsons_data)
plt.title('Distribution of Parkinson\'s Disease Status')
plt.show()

# Feature Scaling, Feature Selection using RFE

# Dropping 'name' (unwanted for the model) and separate features/labels
X = parkinsons_data.drop(['name', 'status'], axis=1)
Y = parkinsons_data['status']

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Recursive Feature Elimination
rfe = RFE(estimator=LogisticRegression(max_iter=1000), n_features_to_select=10)
X_selected = rfe.fit_transform(X_scaled, y)


# Train_Test_Split
X_train, X_test, y_train, y_test = train_test_split(X_selected, Y, test_size=0.2,stratify=Y, random_state=42)

# SMOTE Sampling
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)


# Models:

# KNN:
# KNN - Hyperparameter tuning
knn = KNeighborsClassifier()
params_knn = {
    'n_neighbors': list(range(3, 20)),
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}
knn_cv = RandomizedSearchCV(knn, params_knn, scoring='f1', n_iter=20, cv=5, random_state=42)
knn_cv.fit(X_train_sm, y_train_sm)
knn_best = knn_cv.best_estimator_
y_pred_knn = knn_best.predict(X_test)


# FNN:
# MLP Classifier (Feedforward Neural Network)
mlp = MLPClassifier(max_iter=1000)
params_mlp = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50)],
    'activation': ['relu', 'tanh'],
    'solver': ['adam', 'sgd'],
    'alpha': [0.0001, 0.001, 0.01]
}
mlp_cv = RandomizedSearchCV(mlp, params_mlp, scoring='f1', n_iter=20, cv=5, random_state=42)
mlp_cv.fit(X_train_sm, y_train_sm)
mlp_best = mlp_cv.best_estimator_
y_pred_mlp = mlp_best.predict(X_test)


# Evaluation Function
def print_metrics(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))

print_metrics("KNN", y_test, y_pred_knn)
print_metrics("Feedforward Neural Network", y_test, y_pred_mlp)








