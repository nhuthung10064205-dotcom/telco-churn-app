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
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Dự đoán khách hàng rời bỏ", layout="wide")
st.title("Hệ thống dự đoán khách hàng rời bỏ dịch vụ viễn thông")
st.caption("Mô hình XGBoost kết hợp giải thích nguyên nhân bằng SHAP")


def _patch_simple_imputer(obj):
    """Tương thích SimpleImputer khi tải mô hình sklearn cũ trên bản mới."""
    if isinstance(obj, SimpleImputer) and not hasattr(obj, "_fill_dtype"):
        obj._fill_dtype = obj.statistics_.dtype
    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            _patch_simple_imputer(step)
    if hasattr(obj, "transformers_"):
        for _, trans, _ in obj.transformers_:
            _patch_simple_imputer(trans)


@st.cache_resource
def load_pipeline():
    pipe = joblib.load("churn_pipeline.joblib")
    _patch_simple_imputer(pipe)
    return pipe


pipeline = load_pipeline()

LABELS = {
    "Male": "Nam",
    "Female": "Nữ",
    "Yes": "Có",
    "No": "Không",
    "No phone service": "Không dùng điện thoại",
    "No internet service": "Không dùng Internet",
    "Fiber optic": "Cáp quang",
    "DSL": "DSL",
    "Month-to-month": "Theo từng tháng",
    "One year": "1 năm",
    "Two year": "2 năm",
    "Electronic check": "Séc điện tử",
    "Mailed check": "Séc bưu điện",
    "Bank transfer (automatic)": "Chuyển khoản tự động",
    "Credit card (automatic)": "Thẻ tín dụng tự động",
}

COL_VI = {
    "gender": "Giới tính",
    "SeniorCitizen": "Cao tuổi",
    "Partner": "Có vợ/chồng",
    "Dependents": "Người phụ thuộc",
    "tenure": "Số tháng gắn bó",
    "PhoneService": "Dịch vụ điện thoại",
    "MultipleLines": "Nhiều đường dây",
    "InternetService": "Dịch vụ Internet",
    "OnlineSecurity": "Bảo mật trực tuyến",
    "OnlineBackup": "Sao lưu trực tuyến",
    "DeviceProtection": "Bảo vệ thiết bị",
    "TechSupport": "Hỗ trợ kỹ thuật",
    "StreamingTV": "Truyền hình TV",
    "StreamingMovies": "Xem phim Movies",
    "Contract": "Hợp đồng",
    "PaperlessBilling": "Hóa đơn điện tử",
    "PaymentMethod": "Thanh toán",
    "MonthlyCharges": "Cước hàng tháng",
    "TotalCharges": "Tổng cước đã trả",
}


def vi(val):
    return LABELS.get(val, val)


def pretty_feature_name(raw_name: str) -> str:
    """Chuyển tên cột kiểu cat__Contract_Month-to-month thành tiếng Việt dễ đọc."""
    name = str(raw_name)
    for prefix in ("cat__", "num__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name in COL_VI:
        return COL_VI[name]
    for col, col_vi in COL_VI.items():
        if name.startswith(col + "_"):
            val = name[len(col) + 1:]
            return f"{col_vi}: {LABELS.get(val, val)}"
    return name


st.sidebar.header("Thông tin khách hàng")
gender = st.sidebar.selectbox("Giới tính", ["Male", "Female"], format_func=vi)
age = st.sidebar.slider("Tuổi khách hàng", min_value=18, max_value=100, value=35)
senior = 1 if age >= 65 else 0
st.sidebar.caption(
    f"Phân loại mô hình: **{'Cao tuổi (≥ 65)' if senior == 1 else 'Chưa cao tuổi (< 65)'}**"
)
partner = st.sidebar.selectbox("Có vợ/chồng", ["Yes", "No"], format_func=vi)
dependents = st.sidebar.selectbox("Có người phụ thuộc", ["Yes", "No"], format_func=vi)
tenure = st.sidebar.slider("Số tháng gắn bó", 0, 72, 12)
phone_service = st.sidebar.selectbox("Dịch vụ điện thoại", ["Yes", "No"], format_func=vi)
multiple_lines = st.sidebar.selectbox(
    "Nhiều đường dây", ["No", "Yes", "No phone service"], format_func=vi
)
internet_service = st.sidebar.selectbox(
    "Dịch vụ Internet", ["Fiber optic", "DSL", "No"], format_func=vi
)
online_security = st.sidebar.selectbox(
    "Bảo mật trực tuyến", ["No", "Yes", "No internet service"], format_func=vi
)
online_backup = st.sidebar.selectbox(
    "Sao lưu trực tuyến", ["No", "Yes", "No internet service"], format_func=vi
)
device_protection = st.sidebar.selectbox(
    "Bảo vệ thiết bị", ["No", "Yes", "No internet service"], format_func=vi
)
tech_support = st.sidebar.selectbox(
    "Hỗ trợ kỹ thuật", ["No", "Yes", "No internet service"], format_func=vi
)
streaming_tv = st.sidebar.selectbox(
    "Truyền hình trực tuyến (TV)", ["No", "Yes", "No internet service"], format_func=vi
)
streaming_movies = st.sidebar.selectbox(
    "Xem phim trực tuyến (Movies)", ["No", "Yes", "No internet service"], format_func=vi
)
contract = st.sidebar.selectbox(
    "Loại hợp đồng", ["Month-to-month", "One year", "Two year"], format_func=vi
)
paperless_billing = st.sidebar.selectbox("Hóa đơn điện tử", ["Yes", "No"], format_func=vi)
payment_method = st.sidebar.selectbox(
    "Phương thức thanh toán",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
    format_func=vi,
)
monthly_charges = st.sidebar.number_input(
    "Cước hàng tháng (USD)", min_value=0.0, value=70.0, step=1.0
)
total_charges = st.sidebar.number_input(
    "Tổng cước đã trả (USD)",
    min_value=0.0,
    value=float(tenure * monthly_charges),
    step=10.0,
)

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
    st.caption("Thanh màu đỏ (+) làm TĂNG nguy cơ rời bỏ • Thanh màu xanh (−) giúp GIỮ chân khách hàng")
    preprocessor = pipeline.named_steps[list(pipeline.named_steps.keys())[0]]
    model = pipeline.named_steps[list(pipeline.named_steps.keys())[-1]]

    X_trans = preprocessor.transform(input_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    feature_names_vi = [pretty_feature_name(n) for n in preprocessor.get_feature_names_out()]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_trans)
    shap_exp = shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=X_trans[0],
        feature_names=feature_names_vi,
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(shap_exp, max_display=10, show=False)
    st.pyplot(fig, bbox_inches="tight")
