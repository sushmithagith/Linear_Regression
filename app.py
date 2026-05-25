import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Salary Prediction App",
    layout="wide"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("Salary Prediction using Linear Regression")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("Salary.csv")

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load("salary_model.pkl")

# ---------------------------------------------------
# DATASET
# ---------------------------------------------------

# ---------------------------------------------------
# HEATMAP
# ---------------------------------------------------

st.header(" Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8,5))
corr = df.corr()
sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    ax=ax
)

st.pyplot(fig)

# ---------------------------------------------------
# HISTOGRAM
# ---------------------------------------------------

st.header(" Histogram")

df.hist(figsize=(10,6))

st.pyplot(plt.gcf())

# ---------------------------------------------------
# SCATTER PLOT
# ---------------------------------------------------

st.header(" Scatter Plot")

fig2, ax2 = plt.subplots(figsize=(8,5))

sns.scatterplot(
    x='YearsExperience',
    y='Salary',
    data=df,
    ax=ax2
)

ax2.set_title("YearsExperience vs Salary")

st.pyplot(fig2)



X = df[['YearsExperience']]

Y = df['Salary']


# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)



# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

Y_pred = model.predict(X_test)

# ---------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------

st.header(" Model Evaluation")

mae = mean_absolute_error(Y_test, Y_pred)

mse = mean_squared_error(Y_test, Y_pred)

r2 = r2_score(Y_test, Y_pred)

st.write("Mean Absolute Error:", mae)

st.write("Mean Squared Error:", mse)

st.write("R2 Score:", r2)

# ---------------------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------------------

st.header(" Actual vs Predicted")

comparison = pd.DataFrame({
    'Actual Salary': Y_test,
    'Predicted Salary': Y_pred
})

st.write(comparison.head())

# ---------------------------------------------------
# REGRESSION LINE
# ---------------------------------------------------

st.header(" Regression Line")

fig3, ax3 = plt.subplots(figsize=(8,5))

ax3.scatter(X, Y)

ax3.plot(
    X,
    model.predict(X),
    color='red'
)

ax3.set_xlabel("YearsExperience")

ax3.set_ylabel("Salary")

ax3.set_title("Linear Regression Line")

st.pyplot(fig3)

# ---------------------------------------------------
# RESIDUAL ANALYSIS
# ---------------------------------------------------

st.header(" Residual Analysis")

residuals = Y_test - Y_pred

fig4, ax4 = plt.subplots(figsize=(8,5))

sns.histplot(
    residuals,
    kde=True,
    ax=ax4
)

ax4.set_title("Residual Distribution")

st.pyplot(fig4)

# ---------------------------------------------------
# INTERCEPT & COEFFICIENT
# ---------------------------------------------------

st.header("Model Parameters")

st.write("Intercept:")

st.write(model.intercept_)

st.write("Coefficient:")

st.write(model.coef_)

# ---------------------------------------------------
# USER INPUT
# ---------------------------------------------------

st.sidebar.header("Predict Salary")

experience = st.sidebar.slider(
    "Years of Experience",
    float(df['YearsExperience'].min()),
    float(df['YearsExperience'].max()),
    5.0
)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

input_data = pd.DataFrame({
    'YearsExperience': [experience]
})

prediction = model.predict(input_data)

# ---------------------------------------------------
# DISPLAY PREDICTION
# ---------------------------------------------------

st.header("Salary Prediction")

st.success(
    f"Predicted Salary: ₹ {prediction[0]:,.2f}"
)
