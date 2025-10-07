import streamlit as st
import pandas as pd
import joblib

# Load mô hình, scaler và danh sách cột
model = joblib.load('random_forest_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_columns = joblib.load('feature_columns.pkl')

# Giao diện Streamlit
st.title("Bộ Trắc Nghiệm Trầm Cảm")

# Nhập liệu từ người dùng
age = st.number_input("Tuổi", min_value=10, max_value=100, value=20)
gender = st.selectbox("Giới tính", ["Male", "Female"])
city = st.selectbox("Thành phố", ["City1", "City2", "City3"])  # Thay bằng danh sách thực tế
profession = st.selectbox("Nghề nghiệp", ["Student", "Part-time", "Full-time"])  # Thay bằng danh sách thực tế
academic_pressure = st.slider("Áp lực học tập", 0, 10, 5)
work_pressure = st.slider("Áp lực công việc", 0, 10, 5)
cgpa = st.number_input("CGPA", min_value=0.0, max_value=4.0, value=3.0)
study_satisfaction = st.slider("Mức độ hài lòng với học tập", 0, 10, 5)
job_satisfaction = st.slider("Mức độ hài lòng với công việc", 0, 10, 5)
sleep_duration = st.number_input("Thời gian ngủ trung bình (giờ)", min_value=0.0, max_value=24.0, value=6.0)
dietary_habits = st.selectbox("Thói quen ăn uống", ["Healthy", "Moderate", "Unhealthy"])  # Thay bằng danh sách thực tế
degree = st.selectbox("Bằng cấp", ["High School", "Bachelor", "Master"])  # Thay bằng danh sách thực tế
suicidal_thoughts = st.selectbox("Bạn đã từng có ý nghĩ tự tử?", ["Yes", "No"])
work_study_hours = st.number_input("Số giờ học/làm việc mỗi ngày", min_value=0.0, max_value=24.0, value=8.0)
financial_stress = st.slider("Áp lực tài chính", 0, 10, 5)
family_history = st.selectbox("Tiền sử gia đình về bệnh tâm lý", ["Yes", "No"])

# Xử lý input
input_data = {
    'Age': age,
    'Gender': 1 if gender == "Male" else 0,
    'Work Pressure': work_pressure,
    'Academic Pressure': academic_pressure,
    'CGPA': cgpa,
    'Study Satisfaction': study_satisfaction,
    'Job Satisfaction': job_satisfaction,
    'Sleep Duration': sleep_duration,
    'Work/Study Hours': work_study_hours,
    'Financial Stress': financial_stress,
    'Have you ever had suicidal thoughts ?': 1 if suicidal_thoughts == "Yes" else 0,
    'Family History of Mental Illness': 1 if family_history == "Yes" else 0,
    f'City_{city}': 1,
    f'Profession_{profession}': 1,
    f'Dietary Habits_{dietary_habits}': 1,
    f'Degree_{degree}': 1

}

# Tạo DataFrame từ input
input_df = pd.DataFrame([input_data])

# Điền các cột còn lại bằng 0
for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Sắp xếp lại cột theo thứ tự của feature_columns
input_df = input_df[feature_columns]

# Chuẩn hóa dữ liệu
numeric_columns = ['Age', 'CGPA', 'Sleep Duration', 'Work Pressure', 'Academic Pressure', 'Study Satisfaction', 'Job Satisfaction', 'Work/Study Hours', 'Financial Stress']
input_df[numeric_columns] = scaler.transform(input_df[numeric_columns])

# Dự đoán
if st.button("Dự đoán"):
    prediction = model.predict(input_df)
    result = "Có khả năng bị trầm cảm" if prediction[0] == 1 else "Không có dấu hiệu trầm cảm"
    st.write(f"Kết quả: {result}")