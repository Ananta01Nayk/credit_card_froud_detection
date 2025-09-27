import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Title
st.title("💳 Credit Card Fraud Detection App")

# Sidebar
st.sidebar.header("Upload & Settings")

# --- Load Dataset (default from online URL) ---
@st.cache_data
def load_data():
    df = pd.read_csv('creditcard.csv')
    return df

# File upload (optional)
uploaded_file = st.sidebar.file_uploader("Upload a CSV file (optional)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Using uploaded dataset")
else:
    df = load_data()
    st.info("ℹ️ Using online dataset (Credit Card Fraud from GitHub)")

# Show Data Preview
st.subheader("📂 Dataset Preview")
st.write(df.head())
st.write("Shape of data:", df.shape)
st.write("Columns:", df.columns.tolist())

# Correlation Heatmap
if st.checkbox("Show Correlation Heatmap"):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# --- Training Section ---
target_col = st.sidebar.selectbox("Select Target Column", df.columns, index=len(df.columns)-1)
X = df.drop(target_col, axis=1)
y = df[target_col]

# Train-Test Split
test_size = st.sidebar.slider("Test Size (%)", 10, 50, 20) / 100
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training
st.subheader("⚡ Model Training")
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train_scaled, y_train)
y_pred = clf.predict(X_test_scaled)

# Model Performance
st.subheader("📊 Model Evaluation")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
fig2, ax2 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2)
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
st.pyplot(fig2)

# Predict on Custom Input
st.subheader("🧾 Try Prediction on Custom Data")
input_data = {}
for col in X.columns:
    val = st.number_input(
        f"Enter {col}",
        float(df[col].min()),
        float(df[col].max()),
        float(df[col].mean())
    )
    input_data[col] = val

if st.button("Predict Fraud / Legit"):
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    prediction = clf.predict(input_scaled)[0]
    if prediction == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")
