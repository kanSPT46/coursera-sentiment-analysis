"""Đối chiếu dữ liệu, số đo và Pipeline trong gói tiểu luận."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from app import MODEL_PATH, predict
from common import clean_text, group_split, load_clean, metrics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "ket_qua"
DATA = ROOT / "du_lieu" / "reviews_by_course.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    # Đối chiếu với dữ liệu, mô hình và các bảng kết quả của gói nộp tiểu luận.
    audit = read_json(RESULTS / "audit.json")
    config = read_json(RESULTS / "run_config.json")
    verify(hashlib.sha256(DATA.read_bytes()).hexdigest() == audit["raw_sha256"],
           "Tệp CSV không khớp mã SHA-256 trong báo cáo.")
    data, steps = load_clean(DATA, verbose=False)
    saved_steps = read_json(RESULTS / "data_steps.json")
    verify(saved_steps == json.loads(json.dumps(steps)),
           "Số mẫu theo từng bước xử lý khác báo cáo.")

    scores = pd.read_csv(RESULTS / "results_per_seed.csv").set_index(["seed", "model"])
    split_sizes = pd.read_csv(RESULTS / "split_sizes.csv").set_index("seed")
    for seed in config["seeds"]:
        # Tái tạo phép chia rồi tính lại độ đo từ từng tệp dự đoán đã lưu.
        train, test = group_split(data, seed)
        train_rows, test_rows = data.iloc[train], data.iloc[test]
        train_courses, test_courses = set(train_rows.CourseId), set(test_rows.CourseId)
        verify(train_courses.isdisjoint(test_courses), f"Trùng khóa học ở seed {seed}.")
        expected_size = [len(train), len(test), len(train_courses), len(test_courses)]
        size_columns = ["train", "test", "train_courses", "test_courses"]
        np.testing.assert_array_equal(split_sizes.loc[seed, size_columns], expected_size)
        ref = pd.read_csv(RESULTS / f"test_preds_seed{seed}.csv")
        np.testing.assert_array_equal(ref["row_id"], test)
        np.testing.assert_array_equal(ref["y_true"], test_rows.y)
        base = np.full(len(test), int(train_rows.y.mode().iat[0]))
        model_predictions = {"BASE": base, **{m: ref[m] for m in ("CNB", "LR", "SVM", "RF")}}
        for model, predicted in model_predictions.items():
            measured = metrics(ref["y_true"], predicted)
            recorded = scores.loc[(seed, model), list(measured)]
            np.testing.assert_allclose(list(measured.values()), recorded, atol=1e-10, rtol=0)
        if seed == 42:
            cm = confusion_matrix(ref["y_true"], ref["SVM"], labels=[0, 1, 2])
            np.testing.assert_array_equal(cm, audit["cm"])

    svm_f1 = scores.xs("SVM", level="model")["macro_f1"].mean()
    verify(round(svm_f1, 4) == 0.6305, "Macro-F1 trung bình của Linear SVM khác báo cáo.")
    print(f"Dữ liệu và kết quả ba seed khớp. Macro-F1 trung bình Linear SVM: {svm_f1:.4f}")

    traditional = pd.read_csv(RESULTS / "pilot/test_preds_seed42.csv")
    distilbert = pd.read_csv(RESULTS / "pilot_bert/test_predictions.csv")
    np.testing.assert_array_equal(traditional[["row_id", "y_true"]], distilbert[["row_id", "y_true"]])
    verify(len(traditional) == 300, "Số mẫu kiểm thử thăm dò khác báo cáo.")
    lr_f1 = metrics(traditional["y_true"], traditional["LR"])["macro_f1"]
    bert_f1 = metrics(distilbert["y_true"], distilbert["transformer"])["macro_f1"]
    verify((round(lr_f1, 4), round(bert_f1, 4)) == (0.5383, 0.4791),
           "Macro-F1 thăm dò khác báo cáo.")
    print(f"Khớp 300 mẫu kiểm thử thăm dò. Macro-F1 LR: {lr_f1:.4f}, DistilBERT: {bert_f1:.4f}")

    pipeline = joblib.load(MODEL_PATH)
    demo = pd.read_csv(RESULTS / "demo_cases.csv")
    for case in demo.itertuples():
        label, class_scores = predict(pipeline, clean_text(case.text))
        verify(label == case.pred and round(float(class_scores[label]), 3) == case.score,
               f"Pipeline cho kết quả khác ở ca kiểm thử số {case.Index + 1}.")
    print(f"Pipeline nạp được và tái hiện {len(demo)} dự đoán Streamlit đã ghi.")


if __name__ == "__main__":
    main()
