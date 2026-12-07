"""Ứng dụng phân loại cảm xúc. Chạy bằng streamlit run ma_nguon/app.py."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from common import clean_text

LABELS = {0: "Tiêu cực", 1: "Trung lập", 2: "Tích cực"}
EXAMPLES = [
    "The instructor explains everything clearly.",
    "Not worth the time, very confusing.",
    "Good content but the audio quality is terrible.",
    "not boring at all",
]
MODEL_PATH = Path(__file__).resolve().parents[1] / "mo_hinh" / "best_model.joblib"


@st.cache_resource
def load_model():
    # Giữ Pipeline đã nạp khi người dùng thay đổi dữ liệu nhập trên giao diện.
    return joblib.load(MODEL_PATH)


def predict(model, cleaned):
    text = [cleaned]
    label = int(model.predict(text)[0])
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(text)[0]
    else:
        # Linear SVM cho điểm quyết định. Chuẩn hóa để vẽ biểu đồ điểm tương đối.
        logits = model.decision_function(text)[0]
        weights = np.exp(logits - logits.max())
        scores = weights / weights.sum()
    return label, dict(zip(model.classes_, scores))


def main():
    st.set_page_config(page_title="Cảm xúc đánh giá khóa học", page_icon="📚")
    st.title("Cảm xúc đánh giá khóa học")
    st.write("Nhập một đánh giá khóa học bằng tiếng Anh hoặc chọn một ví dụ.")
    if not MODEL_PATH.is_file():
        st.error("Thiếu mo_hinh/best_model.joblib. Chạy bước huấn luyện trong README để tạo mô hình.")
        return
    model = load_model()
    st.caption(f"Mô hình: {type(model.named_steps['clf']).__name__} · TF-IDF")
    choice = st.selectbox("Đánh giá mẫu", ["Tự nhập", *EXAMPLES])
    text = st.text_area("Nội dung đánh giá", value="" if choice == "Tự nhập" else choice, key=choice)
    if not st.button("Dự đoán", type="primary"):
        return
    # Dùng lại tiền xử lý của bước huấn luyện trước khi gọi Pipeline.
    cleaned = clean_text(text)
    if not any(char.isalpha() for char in cleaned):
        st.warning("Vui lòng nhập đánh giá có chứa chữ.")
        return
    label, scores = predict(model, cleaned)
    st.success(f"Dự đoán: {LABELS[label]} · điểm {scores[label]:.3f}")
    st.bar_chart(pd.DataFrame({"Nhãn": [LABELS[i] for i in LABELS],
                               "Điểm mô hình": [scores[i] for i in LABELS]}),
                 x="Nhãn", y="Điểm mô hình")
    st.caption("Điểm mô hình chưa được hiệu chỉnh trên một tập riêng.")


if __name__ == "__main__":
    main()
