import streamlit as st
import hashlib

# --------------------------- 1. Login ---------------------------
def check_password():
    def hash_password(password):
        return hashlib.sha256(password.encode()).hexdigest()

    credentials = {
        "admin": hash_password("1234"),
        "user": hash_password("abcd"),
        "abcd": hash_password("abcd")
    }

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("🔐 Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            if username in credentials and credentials[username] == hash_password(password):
                st.session_state["authenticated"] = True
                st.success("Login successful!")
                st.experimental_rerun()
            else:
                st.error("Invalid username or password")
        st.stop()

check_password()

# --------------------------- 2. Imports ---------------------------
import pandas as pd
import numpy as np
import platform
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pickle

st.set_page_config(layout="wide")
st.title("🔌 Residential Energy Consumption Classification (Logistic Regression)")

# --------------------------- 3. Data Upload ---------------------------
st.header("📁 Upload Data")
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, parse_dates=[['Date', 'Time']])
    df.set_index('Date_Time', inplace=True)
    df['hour'] = df.index.hour
    st.dataframe(df.head())

    # --------------------------- 4. Preprocessing ---------------------------
    st.header("⚙️ Preprocessing")
    q_low = df['Global_active_power'].quantile(0.01)
    q_hi = df['Global_active_power'].quantile(0.99)
    df_filtered = df[(df['Global_active_power'] > q_low) & (df['Global_active_power'] < q_hi)]

    threshold = df_filtered['Global_active_power'].median()
    df_filtered['Target'] = (df_filtered['Global_active_power'] > threshold).astype(int)

    st.write("Converted target to binary:")
    st.write(df_filtered['Target'].value_counts())

    # --------------------------- 5. Feature Engineering ---------------------------
    st.header("🧠 Model Training")
    X = df_filtered.drop(['Global_active_power', 'Target'], axis=1)
    y = df_filtered['Target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.metric("Accuracy", f"{acc*100:.2f}%")
    st.text("Confusion Matrix:")
    st.write(confusion_matrix(y_test, y_pred))
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

    # Save model
    with open("logistic_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # --------------------------- 6. Prediction Form ---------------------------
    st.header("🔮 Predict with Your Input")
    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            global_reactive_power = st.number_input("Global Reactive Power", min_value=0.0, max_value=1.0, value=0.1)
            voltage = st.number_input("Voltage", min_value=100.0, max_value=300.0, value=240.0)
        with col2:
            global_intensity = st.number_input("Global Intensity", min_value=0.0, max_value=30.0, value=10.0)
            sub_metering_1 = st.number_input("Sub Metering 1", min_value=0, max_value=100, value=0)
        with col3:
            sub_metering_2 = st.number_input("Sub Metering 2", min_value=0, max_value=100, value=0)
            sub_metering_3 = st.number_input("Sub Metering 3", min_value=0, max_value=100, value=0)
            hour = st.slider("Hour of the Day", min_value=0, max_value=23, value=12)

        submitted = st.form_submit_button("Predict")

        if submitted:
            input_data = pd.DataFrame([[global_reactive_power, voltage, global_intensity,
                                        sub_metering_1, sub_metering_2, sub_metering_3, hour]],
                                      columns=["Global_reactive_power", "Voltage", "Global_intensity",
                                               "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "hour"])
            pred_class = model.predict(input_data)[0]
            label = "High" if pred_class == 1 else "Low"
            st.success(f"🔍 Predicted Consumption Class: **{label} Consumption**")
