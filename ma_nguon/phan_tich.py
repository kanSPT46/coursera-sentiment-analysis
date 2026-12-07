"""Tao hinh EDA va doi chieu ket qua kiem thu cho bao cao."""
import argparse
import hashlib
import json
import os
import platform
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import classification_report, confusion_matrix

from common import TOKEN_PATTERN, group_split, guess_lang, load_clean, row_split


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Tiêu cực", "Trung lập", "Tích cực"]
MODELS = ["CNB", "LR", "SVM", "RF"]


def eda(raw, df, figs):
    lengths = df.clean.map(lambda s: len(re.findall(TOKEN_PATTERN, s)))
    courses = df.groupby("CourseId").size()
    info = dict(raw_courses=raw.CourseId.nunique(), stars=raw.Label.value_counts().sort_index().to_dict(),
                words=dict(mean=lengths.mean(), median=lengths.median(), p95=lengths.quantile(.95),
                           p99=lengths.quantile(.99), max=int(lengths.max()), short=float((lengths <= 3).mean()),
                           by_class=lengths.groupby(df.y).agg(["mean", "median"]).to_dict("index")),
                courses=dict(mean=courses.mean(), median=courses.median(), p90=courses.quantile(.9),
                             max=int(courses.max()), under5=int((courses < 5).sum())),
                languages=df.Review.map(guess_lang).value_counts().to_dict())
    for series, fname, label in [(lengths, "len_hist", "Số token mỗi đánh giá"),
                                  (courses, "rev_per_course", "Số đánh giá mỗi khóa học")]:
        # Giới hạn biểu đồ đến phân vị 99 để dễ đọc. Thống kê ở trên dùng toàn bộ tập.
        fig, ax = plt.subplots(figsize=(6.5, 2.55), layout="constrained")
        ax.hist(series[series <= series.quantile(.99)], bins=30, color="#215d78", edgecolor="white")
        ax.set(xlabel=label, ylabel="Tần số")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figs / f"{fname}.png", dpi=190)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), layout="constrained")
    stop = ENGLISH_STOP_WORDS - {"not", "no", "nor", "never"}
    for i, ax in enumerate(axes):
        words = Counter(w for t in df.loc[df.y == i, "clean"] for w in re.findall(TOKEN_PATTERN, t) if w not in stop)
        if words:
            labels, counts = zip(*reversed(words.most_common(6)))
            ax.barh(labels, counts, color=["#a94f40", "#87704b", "#215d78"][i])
        ax.set_title(NAMES[i], loc="left", fontweight="bold")
        ax.set_xlabel("Số lần xuất hiện")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figs / "top_words.png", dpi=190)
    plt.close(fig)
    return info


def macro_f1(cm):
    totals = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2 * np.diagonal(cm, axis1=-2, axis2=-1), totals,
                     out=np.zeros(totals.shape), where=totals != 0).mean(axis=-1)


def audit(df, out, info, data, seed):
    preds = pd.read_csv(out / f"test_preds_seed{seed}.csv")
    res = pd.read_csv(out / "results_per_seed.csv")
    models = [model for model in MODELS if model in preds]
    rank = res[res.model.isin(models)].groupby("model").macro_f1.mean().nlargest(2).index.tolist()
    if len(rank) < 2:
        raise ValueError("Cần ít nhất hai mô hình có dự đoán và kết quả đã lưu để so sánh.")
    tr, te = group_split(df, seed)
    d = df.iloc[te].reset_index(drop=True)
    if not (np.array_equal(preds.row_id, te) and np.array_equal(preds.y_true, d.y)):
        raise ValueError("Tập kiểm thử khác dữ liệu dự đoán đã lưu. Kiểm tra CSV và cấu hình chạy.")
    groups = d.groupby("CourseId").indices
    # Mỗi lần bootstrap lấy lại nguyên khóa học, dùng cùng lượt lấy mẫu cho mọi mô hình.
    weights = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    samples = {}
    reports = []
    for model in models:
        pr = preds[model]
        matrices = np.stack([confusion_matrix(d.y.iloc[ix], pr.iloc[ix], labels=[0, 1, 2]) for ix in groups.values()])
        samples[model] = macro_f1((weights @ matrices.reshape(len(groups), 9)).reshape(-1, 3, 3))
        reports.append(model + "\n" + classification_report(d.y, pr, labels=[0, 1, 2], digits=4, zero_division=0))
    (out / f"classification_reports_seed{seed}.txt").write_text("\n".join(reports), encoding="utf-8")
    top = rank[0]
    wrong = d[["Review", "Label", "y"]].assign(pred=preds[top])
    wrong = wrong[wrong.y != wrong.pred]
    sample = wrong.sample(min(24, len(wrong)), random_state=seed)
    sample.to_csv(out / f"error_sample_seed{seed}.csv", index_label="test_index")
    row_tr, row_te = row_split(df, seed)
    overlap = lambda a, b, col: int(df.iloc[b][col].isin(set(df.iloc[a][col])).sum())
    info.update(rank=rank, ci={m: np.quantile(samples[m], [.025, .975]).tolist() for m in rank},
                ci_diff=np.quantile(samples[top]-samples[rank[1]], [.025, .975]).tolist(),
                cm=confusion_matrix(d.y, preds[top], labels=[0, 1, 2]).tolist(),
                raw_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                clean_overlap=overlap(tr, te, "clean"), row_course_overlap=overlap(row_tr, row_te, "CourseId"),
                row_test=len(row_te),
                environment=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                 numpy=np.__version__, pandas=pd.__version__, cpu=os.cpu_count()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "du_lieu" / "reviews_by_course.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "ket_qua_chay_lai")
    parser.add_argument("--figs", type=Path, help="mặc định lưu hình trong thư mục hinh bên trong --out")
    parser.add_argument("--eda-only", action="store_true")
    args = parser.parse_args()
    figs = args.figs or args.out / "hinh"
    args.out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    config_file = args.out / "run_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else {}
    df, _ = load_clean(args.data, lang=config.get("lang", "en"), sample=config.get("sample"), verbose=False)
    info = eda(pd.read_csv(args.data), df, figs)
    if not args.eda_only:
        audit(df, args.out, info, args.data, config.get("seeds", [42])[0])
    (args.out / "audit.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=lambda v: v.item()),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
