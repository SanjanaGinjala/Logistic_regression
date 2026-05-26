import streamlit as st
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Logistic Regression Classifier",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

.title-box {
    background: linear-gradient(135deg,#2563eb,#7c3aed);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0px 4px 18px rgba(0,0,0,0.3);
}

.card {
    background-color: #1e293b;
    padding: 25px;
    border-radius: 18px;
    margin-top: 20px;
    color: white;
    box-shadow: 0px 4px 14px rgba(0,0,0,0.3);
}

.metric-card {
    background-color: #334155;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: white;
}

.predict-box {
    background: linear-gradient(135deg,#059669,#10b981);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    color: white;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.markdown("""
<div class="title-box">
    <h1>Logistic Regression Classifier</h1>
    <p>
        Predict whether a passenger survived or not using
        <b>Titanic Dataset</b>
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def load_data():
    return sns.load_dataset("titanic")

df = load_data()

# ---------------------------------------------------
# DATA PREPROCESSING
# ---------------------------------------------------

df = df[["survived", "pclass", "age", "fare"]]

df.dropna(inplace=True)

# Features and Target

X = df[["pclass", "age", "fare"]]
y = df["survived"]

# Split Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------------------------------------------
# EVALUATION METRICS
# ---------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# ---------------------------------------------------
# DATASET PREVIEW
# ---------------------------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Titanic Dataset Preview")

st.dataframe(df.head())

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Fare vs Age")

fig, ax = plt.subplots()

scatter = ax.scatter(
    df["age"],
    df["fare"],
    c=df["survived"],
    alpha=0.7
)

ax.set_xlabel("Age")
ax.set_ylabel("Fare")

st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------
# METRICS
# ---------------------------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy:.3f}")
c2.metric("Precision", f"{precision:.3f}")
c3.metric("Recall", f"{recall:.3f}")
c4.metric("F1 Score", f"{f1:.3f}")

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig2, ax2 = plt.subplots()

im = ax2.imshow(cm)

ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

for i in range(2):
    for j in range(2):
        ax2.text(j, i, cm[i, j],
                 ha="center",
                 va="center",
                 color="white",
                 fontsize=16)

st.pyplot(fig2)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------
# MODEL DETAILS
# ---------------------------------------------------

st.markdown(f"""
<div class="card">
    <h3>Model Parameters</h3>

    <p>
        <b>Coefficients:</b><br>
        Pclass : {model.coef_[0][0]:.3f}<br>
        Age : {model.coef_[0][1]:.3f}<br>
        Fare : {model.coef_[0][2]:.3f}<br><br>

        <b>Intercept:</b> {model.intercept_[0]:.3f}
    </p>

</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# PREDICTION SECTION
# ---------------------------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Predict Survival")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

age = st.slider(
    "Age",
    1,
    80,
    25
)

fare = st.slider(
    "Fare",
    0,
    600,
    50
)

# Predict Button

if st.button("Predict"):

    input_data = np.array([[pclass, age, fare]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        result = "Passenger Survived"
    else:
        result = "Passenger Did Not Survive"

    st.markdown(
        f'''
        <div class="predict-box">
            {result}<br><br>
            Survival Probability: {probability:.2%}
        </div>
        ''',
        unsafe_allow_html=True
    )

st.markdown('</div>', unsafe_allow_html=True)