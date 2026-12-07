"""Huấn luyện và đánh giá các mô hình truyền thống. Kết quả gồm CSV, JSON, TXT và PNG."""
import argparse
import json
import tempfile
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from common import (LABEL_NAMES, TOKEN_PATTERN, group_split, load_clean, mcnemar, metrics, row_split)

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"CNB": "Complement NB", "LR": "Logistic Regression", "SVM": "Linear SVM", "RF": "Random Forest"}


def build_pipe(name, cfg, seed, class_weight="balanced", n_trees=300, memory=None):
    """Ghép TF-IDF và bộ phân loại để chúng được fit cùng nhau trong mỗi fold."""
    tf = TfidfVectorizer(ngram_range=cfg["ngram"], min_df=cfg["min_df"], max_features=cfg["max_features"],
                         sublinear_tf=True, stop_words=cfg["stop"], token_pattern=TOKEN_PATTERN,
                         dtype=np.float32)
    cw = class_weight
    if name == "CNB":
        clf = ComplementNB()
    elif name == "LR":
        clf = LogisticRegression(max_iter=300, class_weight=cw, random_state=seed)
    elif name == "SVM":
        clf = LinearSVC(class_weight=cw, random_state=seed)
    elif name == "RF":
        clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=seed,
                                     class_weight="balanced_subsample" if cw else None)
    else:
        raise ValueError(name)
    return Pipeline([("tfidf", tf), ("clf", clf)], memory=memory)


def cfg_for(name, base):
    if name == "RF":   # RF tren TF-IDF thua rat cham -> dung unigram, it dac trung hon
        return dict(base, ngram=(1, 1), max_features=20000)
    return base


def undersample(df_tr, pos_ratio, seed):
    """Giam mau lop tich cuc con pos_ratio x (trung binh hai lop thieu so)."""
    n_min = int(df_tr[df_tr.y != 2].groupby("y").size().mean())
    pos = df_tr[df_tr.y == 2].sample(min(int(pos_ratio * n_min), (df_tr.y == 2).sum()), random_state=seed)
    return pd.concat([df_tr[df_tr.y != 2], pos]).sample(frac=1, random_state=seed)


def fit_eval(name, cfg, df, tr, te, seed, params=None, class_weight="balanced", n_trees=300, train_df=None):
    pipe = build_pipe(name, cfg_for(name, cfg), seed, class_weight, n_trees)
    if params:
        pipe.set_params(**params)
    d_tr = df.iloc[tr] if train_df is None else train_df
    t0 = time.time(); pipe.fit(d_tr["clean"], d_tr["y"]); t_fit = time.time() - t0
    t0 = time.time(); pred = pipe.predict(df.iloc[te]["clean"]); t_pred = time.time() - t0
    m = metrics(df.iloc[te]["y"], pred)
    m.update(fit_s=t_fit, pred_s=t_pred)
    return m, pred, pipe



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "du_lieu" / "reviews_by_course.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "ket_qua_chay_lai")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=42)
    ap.add_argument("--lang", choices=["en", "all"], default="en")
    ap.add_argument("--fast", action="store_true", help="chay thu: lay mau 30k dong, luoi nho, RF 100 cay")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--reuse-results", action="store_true", help="tạo lại thống kê và đồ thị từ các kết quả trong --out")
    a = ap.parse_args()

    if a.seeds < 1:
        ap.error("--seeds phải lớn hơn hoặc bằng 1")
    if a.sample is not None and a.sample < 1:
        ap.error("--sample phải lớn hơn hoặc bằng 1")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    sample = a.sample or (30000 if a.fast else None)
    n_trees = 100 if a.fast else 300
    seeds = [a.seed_start + i for i in range(a.seeds)]
    base = dict(ngram=(1, 2), min_df=3, max_features=50000, stop=None)
    grids = {
        "CNB": {"clf__alpha": [0.1, 0.5, 1.0]},
        "LR": {"clf__C": [1, 10] if a.fast else [0.1, 1, 10]},
        "SVM": {"clf__C": [0.1, 0.5] if a.fast else [0.1, 0.5, 1]},
        "RF": {},
    }
    models = ["CNB", "LR", "SVM"] + ([] if a.no_rf else ["RF"])

    # Tập dữ liệu sau lọc và khử trùng là đầu vào chung trước khi chia theo khóa.
    df, steps = load_clean(a.data, lang=a.lang, sample=sample)
    (out / "data_steps.json").write_text(json.dumps(steps, indent=2), encoding="utf-8")
    print("phan bo lop:", (df.y.value_counts(normalize=True).sort_index() * 100).round(2).to_dict())
    # Với mỗi seed, khóa trong tập kiểm thử được giữ riêng khỏi quá trình chọn siêu tham số.
    tr0, te0 = group_split(df, seeds[0])
    rows, preds0, configs, split_rows = [], {}, [], []
    if a.reuse_results:
        configs = json.loads((out / "tuning.json").read_text())
        res = pd.read_csv(out / "results_per_seed.csv")
        if [conf["seed"] for conf in configs] != seeds:
            raise ValueError("Seed khong khop voi ket qua da luu")
        saved_preds = out / f"test_preds_seed{seeds[0]}.csv"
        if saved_preds.is_file():
            ref = pd.read_csv(saved_preds)
            if not np.array_equal(ref.row_id, te0) or not np.array_equal(ref.y_true, df.iloc[te0].y):
                raise ValueError("Tap test khong khop voi du doan da luu")
            preds0 = {m: ref[m].to_numpy() for m in models}
        else:
            for model in models:
                _, preds0[model], _ = fit_eval(model, base, df, tr0, te0, seeds[0],
                                                configs[0]["params"][model], n_trees=n_trees)
    else:
        for s in seeds:
            tr, te = (tr0, te0) if s == seeds[0] else group_split(df, s)
            d = df.iloc[tr]
            test = df.iloc[te]
            assert set(d.CourseId).isdisjoint(test.CourseId)
            split_rows.append(dict(seed=s, train=len(d), test=len(test),
                                   train_courses=d.CourseId.nunique(),
                                   test_courses=test.CourseId.nunique(),
                                   **{f"test_{k}": int((test.y == k).sum()) for k in range(3)}))
            best_params, cv_f1 = {}, {}
            with tempfile.TemporaryDirectory() as cache:
                for m in models:
                    if not grids[m]:
                        best_params[m], cv_f1[m] = {}, np.nan
                        continue
                    pipe = build_pipe(m, cfg_for(m, base), s, memory=cache)
                    # Pipeline học từ vựng và IDF trên phần huấn luyện của từng fold CV.
                    gs = GridSearchCV(pipe, grids[m], scoring="f1_macro", refit=False,
                                      cv=StratifiedGroupKFold(3, shuffle=True, random_state=0))
                    t0 = time.time()
                    gs.fit(d["clean"], d["y"], groups=d["CourseId"])
                    best_params[m], cv_f1[m] = gs.best_params_, gs.best_score_
                    print(f"[tune seed {s}] {m}: {gs.best_params_}  CV Macro-F1={gs.best_score_:.4f}  ({time.time()-t0:.0f}s)")
            configs.append(dict(seed=s, params=best_params,
                                cv={m: float(v) for m, v in cv_f1.items() if np.isfinite(v)}))
            # Đường cơ sở luôn chọn nhãn phổ biến nhất trong tập huấn luyện.
            majority = int(d.y.mode().iat[0])
            rows.append(dict(seed=s, model="BASE", **metrics(test.y, np.full(len(test), majority))))
            for m in models:
                met, pred, pipe = fit_eval(m, base, df, tr, te, s, best_params[m], n_trees=n_trees)
                rows.append(dict(seed=s, model=m, **met))
                print(f"[seed {s}] {m:3s}  acc={met['acc']:.4f}  macroF1={met['macro_f1']:.4f}  fit={met['fit_s']:.0f}s")
                if s == seeds[0]:
                    preds0[m] = pred
        pd.DataFrame(split_rows).to_csv(out / "split_sizes.csv", index=False)
        (out / "tuning.json").write_text(json.dumps(configs, indent=2), encoding="utf8")
        res = pd.DataFrame(rows)
        res.to_csv(out / "results_per_seed.csv", index=False)
    # Cấu hình dùng để khảo sát tiếp và chạy ứng dụng được chọn bằng CV ở seed đầu.
    candidates = configs[0]["cv"]
    best = max(candidates, key=candidates.get)
    agg = res.groupby("model").agg(["mean", "std"]).reindex(["BASE"] + models)
    agg.to_csv(out / "results_main.csv")

    # bieu do so sanh
    fig, ax = plt.subplots(figsize=(6, 3.4))
    mu = [agg[("macro_f1", "mean")][m] for m in models]
    sd = [np.nan_to_num(agg[("macro_f1", "std")][m]) for m in models]
    ax.bar([NAMES[m] for m in models], mu, yerr=sd, color="#2a6fb0", capsize=4)
    ax.axhline(agg[("macro_f1", "mean")]["BASE"], color="r", ls="--", label="Đường cơ sở lớp đa số")
    ax.set_ylabel("Macro-F1"); ax.legend(); plt.xticks(rotation=15); fig.tight_layout()
    fig.savefig(out / "compare_macro_f1.png", dpi=200); plt.close()

    # Xếp hạng trên các tập kiểm thử để báo cáo. Xem kết quả từng lớp ở seed đầu.
    top = res[res.model != "BASE"].groupby("model")["macro_f1"].mean().sort_values(ascending=False)
    rep_name = top.index[0]
    yte = df.iloc[te0]["y"].values
    rep = classification_report(yte, preds0[rep_name], labels=[0, 1, 2], target_names=LABEL_NAMES, digits=4, zero_division=0)
    (out / "classification_report_best.txt").write_text(f"Model: {NAMES[rep_name]} (seed {seeds[0]})\n{rep}", encoding="utf8")
    print(f"\n[bao cao] mo hinh Macro-F1 cao nhat: {NAMES[rep_name]}\n{rep}")
    cm = confusion_matrix(yte, preds0[rep_name], labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(["Tiêu cực", "Trung lập", "Tích cực"]); ax.set_yticklabels(["Tiêu cực", "Trung lập", "Tích cực"])
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Nhãn tham chiếu")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=200); plt.close()

    # McNemar giua 2 mo hinh dung dau (seed dau)
    if len(top) >= 2:
        A, B = top.index[0], top.index[1]
        b, c, stat, p = mcnemar(yte, preds0[A], preds0[B])
        txt = f"McNemar {NAMES[A]} vs {NAMES[B]} (seed {seeds[0]}): b={b}, c={c}, chi2={stat:.3f}, p={p:.4g}"
        (out / "mcnemar.txt").write_text(txt, encoding="utf-8"); print("[test]", txt)
    pd.DataFrame({"row_id": te0, "y_true": yte, **{m: preds0[m] for m in models}}).to_csv(
        out / f"test_preds_seed{seeds[0]}.csv", index=False)

    # So sánh trọng số và giảm mẫu trên cùng tập kiểm thử. Giảm mẫu chỉ tác động tập học.
    imb_rows = []
    for conf in configs:
        s = conf["seed"]
        best_params = conf["params"]
        tr, te = group_split(df, s)
        variants = [("Không xử lý", None, None), ("class_weight=balanced", "balanced", None),
                    ("Giảm mẫu lớp tích cực", None, 3)]
        for label, cw, ratio in variants:
            if best == "CNB" and cw:      # ComplementNB khong co class_weight
                continue
            tdf = undersample(df.iloc[tr], ratio, s) if ratio else None
            met, _, _ = fit_eval(best, base, df, tr, te, s, best_params[best], class_weight=cw, train_df=tdf)
            imb_rows.append(dict(seed=s, strategy=label, **met))
    imb = pd.DataFrame(imb_rows).groupby("strategy", sort=False).mean(numeric_only=True)
    imb.to_csv(out / "imbalance.csv")
    print("\n[mat can bang] mo hinh:", NAMES[best]); print(imb[["acc", "macro_f1", "rec_neg", "rec_neu"]].round(4))

    # Thử thay từng thành phần ở seed đầu và đo chênh lệch so với cấu hình chính.
    best_params = configs[0]["params"]
    if not a.skip_ablation:
        s = seeds[0]
        full = res[(res.model == best) & (res.seed == s)].iloc[0]["macro_f1"]
        ab = [("Cấu hình chính", full)]
        def run(cfg, df_, split, cw="balanced"):
            tr, te = split(df_, s)
            return fit_eval(best, cfg, df_, tr, te, s, best_params[best], class_weight=cw)[0]["macro_f1"]
        ab.append(("Chỉ unigram", run(dict(base, ngram=(1, 1)), df, group_split)))
        if best != "CNB":
            ab.append(("Không class_weight", run(base, df, group_split, cw=None)))
        ab.append(("Xóa từ dừng (kể cả phủ định)", run(dict(base, stop="english"), df, group_split)))
        ab.append(("Chia theo dòng", run(base, df, row_split)))
        d_nd, _ = load_clean(a.data, lang=a.lang, dedup_text=False, sample=sample, verbose=False)
        ab.append(("Không khử trùng lặp mức văn bản", run(base, d_nd, group_split)))
        if a.lang == "en":
            d_al, _ = load_clean(a.data, lang="all", sample=sample, verbose=False)
            ab.append(("Giữ đa ngôn ngữ, không lọc", run(base, d_al, group_split)))
        abd = pd.DataFrame(ab, columns=["config", "macro_f1"]); abd["delta"] = abd.macro_f1 - full
        abd.to_csv(out / "ablation.csv", index=False)
        print("\n[ablation]", NAMES[best]); print(abd.round(4).to_string(index=False))

    # Sau khi báo cáo số đo kiểm thử, fit lại trên toàn bộ dữ liệu đã xử lý để chạy demo.
    final = build_pipe(best, cfg_for(best, base), seeds[0])
    final.set_params(**best_params[best]); final.fit(df["clean"], df["y"])
    joblib.dump(final, out / "best_model.joblib", compress=3)
    config = dict(best=best, params=best_params[best], seeds=seeds, lang=a.lang, sample=sample)
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nXong. Da luu ket qua vao {out.resolve()}")


if __name__ == "__main__":
    # Số luồng BLAS ảnh hưởng đến kết quả tối ưu lbfgs của Logistic Regression.
    with threadpool_limits(limits=1, user_api="blas"):
        main()
