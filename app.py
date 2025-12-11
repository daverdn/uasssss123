import streamlit as st
import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Memuat model Random Forest yang telah disimpan menggunakan joblib
model_rf = joblib.load('random_forest_model_compressed.pkl')  # Pastikan model telah disimpan dengan benar

# Judul aplikasi
st.title('Random Forest Diabetes Prediction')

# Memuat LabelEncoder untuk mengonversi data kategorikal
label_encoder = LabelEncoder()

# Form input pengguna
gender = st.selectbox('Gender', ['Female', 'Male'])  # Pilihan Gender
gender = label_encoder.fit_transform([gender])[0]  # Mengonversi ke angka (0 untuk Female, 1 untuk Male)

age = st.number_input('Age', min_value=18, max_value=100, value=30)
hypertension = st.selectbox('Hypertension', [0, 1])  # 0 untuk No, 1 untuk Yes
heart_disease = st.selectbox('Heart Disease', [0, 1])  # 0 untuk No, 1 untuk Yes

# Menangani Smoking History
smoking_history = st.selectbox('Smoking History', ['never', 'current', 'No Info'])  # Pilihan Smoking History
smoking_history = label_encoder.fit_transform([smoking_history])[0]  # Mengonversi ke angka (0, 1, 2)

bmi = st.number_input('BMI', min_value=10.0, max_value=60.0, value=25.0)
HbA1c_level = st.number_input('HbA1c Level', min_value=4.0, max_value=10.0, value=5.5)
blood_glucose_level = st.number_input('Blood Glucose Level', min_value=70.0, max_value=300.0, value=120.0)

# Button untuk prediksi
if st.button('Predict'):
    # Menggabungkan fitur-fitur menjadi array dan memastikan dimensi 2D
    features = np.array([gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level]).reshape(1, -1)
    
    # Memeriksa bentuk data yang akan dimasukkan ke model
    st.write(f"Features: {features}")  # Menampilkan input data
    st.write(f"Shape of input data: {features.shape}")  # Menampilkan bentuk data
    st.write(f"Data types of features: {features.dtype}")  # Menampilkan tipe data fitur

    # Melakukan prediksi menggunakan model Random Forest
    prediction = model_rf.predict(features)
    
    # Menampilkan hasil prediksi
    if prediction[0] == 1:
        st.success('The person is at high risk of diabetes.')
    else:
        st.success('The person is at low risk of diabetes.')
