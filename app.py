import sklearn.compose._column_transformer as _ct

if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Dự đoán khách hàng rời bỏ", layout="wide")
st.title("Hệ thống dự đoán khách hàng rời bỏ dịch vụ viễn thông")
st.caption("Mô hình XGBoost kết hợp giải thích nguyên nhân bằng SHAP")


@st.cache_resource
def load_pipeline():
    return joblib.load("churn_pipeline.joblib")


pipeline = load_pipeline()

st.sidebar.header("Thông tin khách hàng")
gender = st.sidebar.selectbox("Giới tính", ["Male", "Female"])
senior = st.sidebar.selectbox("Khách hàng cao tuổi", [0, 1], format_func=lambda x: "Có" if x == 1 else "Không")
partner = st.sidebar.selectbox("Có vợ/chồng", ["Yes", "No"])
dependents = st.sidebar.selectbox("Có người phụ thuộc", ["Yes", "No"])
tenure = st.sidebar.slider("Số tháng gắn bó (tenure)", 0, 72, 12)
phone_service = st.sidebar.selectbox("Dịch vụ điện thoại", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox("Nhiều đường dây", ["No", "Yes", "No phone service"])
internet_service = st.sidebar.selectbox("Dịch vụ Internet", ["Fiber optic", "DSL", "No"])
online_security = st.sidebar.selectbox("Bảo mật trực tuyến", ["No", "Yes", "No internet service"])
online_backup = st.sidebar.selectbox("Sao lưu trực tuyến", ["No", "Yes", "No internet service"])
device_protection = st.sidebar.selectbox("Bảo vệ thiết bị", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Hỗ trợ kỹ thuật", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.sidebar.selectbox("Loại hợp đồng", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.sidebar.selectbox("Hóa đơn điện tử", ["Yes", "No"])
payment_method = st.sidebar.selectbox(
    "Phương thức thanh toán",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
monthly_charges = st.sidebar.number_input("Cước hàng tháng (USD)", min_value=0.0, value=70.0, step=1.0)
total_charges = st.sidebar.number_input("Tổng cước đã trả (USD)", min_value=0.0, value=float(tenure * monthly_charges), step=10.0)

input_df = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}])

if st.button("Dự đoán nguy cơ rời bỏ", type="primary"):
    prob = float(pipeline.predict_proba(input_df)[0, 1])

    if prob >= 0.7:
        level, color = "Rủi ro CAO", "red"
    elif prob >= 0.4:
        level, color = "Rủi ro TRUNG BÌNH", "orange"
    else:
        level, color = "Rủi ro THẤP", "green"

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Xác suất khách hàng rời bỏ", f"{prob * 100:.1f}%")
    with col2:
        st.markdown(f"### Mức độ: :{color}[{level}]")

    st.subheader("Giải thích nguyên nhân (SHAP)")
    preprocessor = pipeline.named_steps[list(pipeline.named_steps.keys())[0]]
    model = pipeline.named_steps[list(pipeline.named_steps.keys())[-1]]

    X_trans = preprocessor.transform(input_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_trans)
    shap_exp = shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=X_trans[0],
        feature_names=feature_names,
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(shap_exp, max_display=10, show=False)
    st.pyplot(fig, bbox_inches="tight")
