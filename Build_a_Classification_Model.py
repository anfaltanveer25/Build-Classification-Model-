
"""

## Loading the Dataset

In this step, the Wholesale Customers dataset is loaded using Pandas. The first few rows are displayed to understand the structure of the dataset, and the dataset information is checked to identify the number of rows, columns, and data types.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#  load dataset
df=pd.read_csv('Wholesale customers data.csv')
df.head()
df.info()

"""## Checking Missing Values and Duplicate Records

This step checks whether the dataset contains any missing values or duplicate records. The result showed that the dataset has no missing values and no duplicate rows.
"""

#  Missing values
print(df.isnull().sum()) # sum of missing rows
df.duplicated().sum()  #duplicate column

"""## Handling Missing Values

Any missing values in numerical columns are replaced with the column mean. Since there are no categorical columns in this dataset, no categorical missing value handling was required.
"""

#  Handle missing values for numerical columns

numerical_cols=[
  'Channel', 'Region', 'Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen'
]

for col in numerical_cols:
     if df[col].isnull().sum() > 0:
         df[col].fillna(df[col].mean())

print("Null values are handled in numerical columns.")

#Handle missing values for categorical columns
categorical_df = df.select_dtypes(include=['object'])
for col in categorical_df.columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0])

print("Null values are handled in categorical columns.")

"""## Correcting Data Types

The numerical columns are converted to numeric data types to ensure consistency and avoid errors during data analysis and visualization.
"""

#correct data types for numerical columns
for col in numerical_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
print("Data types are corrected for numerical columns.")

"""## Descriptive Statistics

Descriptive statistics are generated to summarize the dataset. These statistics include count, mean, standard deviation, minimum, maximum, and quartile values for each numerical feature.
"""

# descriptive statistics

print(df.describe())
print(df.select_dtypes(include='object').columns)

"""## Histogram Visualization

A histogram is used to visualize the distribution of numerical variables in the dataset. It helps identify the spread of data, skewness, and the presence of potential outliers.

### Observation

Most numerical features are positively skewed, indicating that many customers have lower spending values while a few customers have very high spending amounts. This suggests the presence of outliers in the dataset.
"""

print("======================Visuialization======================")

df.hist(figsize=(15,10), bins=20)

plt.suptitle("Histogram of Wholesale Customers Dataset", fontsize=16)
plt.tight_layout()
plt.show()
plt.savefig('histogram.png')

"""## Train-Test Split

The dataset was divided into training and testing sets using an 80:20 ratio. The training set is used to train the machine learning model, while the testing set is used to evaluate its performance on unseen data. A `random_state` of 42 was used to ensure reproducible results.
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
x= df.drop('Channel', axis=1)
y=df['Channel']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("Training Features:", x_train.shape)
print("Testing Features:", x_test.shape)
print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

"""## Logistic Regression Model

In this step, a Logistic Regression model was trained using the training dataset. The trained model was then used to predict the target values for the testing dataset.

The model's performance was evaluated using the following classification metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted positive instances are actually positive.
- **Recall:** Measures how many actual positive instances are correctly identified.
- **F1 Score:** Provides a balanced measure of Precision and Recall.

### Observation

The evaluation metrics indicate the performance of the Logistic Regression model on the test dataset. These metrics help determine how effectively the model classifies customer categories and can be used to compare its performance with other machine learning algorithms.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model = LogisticRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("=================Logistic Regression=================")
acc=accuracy_score(y_test, y_pred)
prec=precision_score(y_test, y_pred)
rec=recall_score(y_test, y_pred)
f1=f1_score(y_test, y_pred)

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)

"""## Decision Tree Classifier

In this step, a Decision Tree Classifier was trained using the training dataset. The model learns decision rules from the input features to classify the target variable. After training, predictions were made on the testing dataset.

The model was evaluated using the following metrics:

- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** Percentage of correctly predicted positive instances.
- **Recall:** Percentage of actual positive instances correctly identified.
- **F1 Score:** Harmonic mean of Precision and Recall.

### Observation

The Decision Tree model classifies customers by learning decision rules from the dataset. The evaluation metrics indicate how effectively the model performs on unseen data.
"""

from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("===========Decision Tree Classifier Evaluation Metrics=========")
acc=accuracy_score(y_test, y_pred)
prec=precision_score(y_test, y_pred)
rec=recall_score(y_test, y_pred)
f1=f1_score(y_test, y_pred)

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)

"""## Random Forest Classifier

In this step, a Random Forest Classifier was trained using the training dataset. Random Forest combines multiple decision trees to improve prediction accuracy and reduce overfitting. Predictions were then generated for the testing dataset.

The model performance was evaluated using:

- **Accuracy:** Overall prediction accuracy.
- **Precision:** Correctly predicted positive instances.
- **Recall:** Correct identification of actual positive instances.
- **F1 Score:** Balanced measure of Precision and Recall.

### Observation

The Random Forest model generally provides more stable and reliable predictions by combining multiple decision trees. The evaluation metrics help assess its classification performance on the test dataset.
"""

from  sklearn.ensemble import RandomForestClassifier

model=RandomForestClassifier()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("=================Random Forest Classifier=================")
acc=accuracy_score(y_test, y_pred)
prec=precision_score(y_test, y_pred)
rec=recall_score(y_test, y_pred)
f1=f1_score(y_test, y_pred)

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)

"""#Final
high model accuracy is Logistic Regression =0.92
other models accuracy is:
Random Forest= 0.89
Decision Tree=0.88
"""