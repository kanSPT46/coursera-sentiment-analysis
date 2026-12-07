"""Tiền xử lý đánh giá, chia tập theo khóa học và tính độ đo phân loại."""
import re
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

LABEL_NAMES = ["Tieu cuc", "Trung lap", "Tich cuc"]
STAR_TO_CLASS = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
TOKEN_PATTERN = r"(?u)\b\w[\w']*\b"

# Bộ lọc sơ bộ đếm các từ thường gặp trong tiếng Anh, Tây Ban Nha và Bồ Đào Nha.
# Chế độ "en" vẫn giữ đánh giá ngắn và đánh giá chưa xác định được ngôn ngữ.
_EN = set("the and is it of to this that for with are was course very good not in on but have i you be as".split())
_ES = set("el la los las de que y en un una es muy curso para con por del se lo al mas más como excelente buen buena".split())
_PT = set("o a os as do da dos das que e em um uma é muito curso para com não mais como ótimo".split())
_SHORT_NON_EN = set("excelente muito bom bueno buena muy genial gracias obrigado otimo ótimo".split())


def guess_lang(text):
    t = re.findall(r"[^\W\d_]+", str(text).lower())
    if len(t) < 2:
        return "es" if (t and t[0] in _SHORT_NON_EN) else "short"
    a, b, c = (sum(w in s for w in t) for s in (_EN, _ES, _PT))
    m = max(a, b, c)
    if m == 0:
        return "unk"
    return "en" if a == m else ("es" if b >= c else "pt")


def clean_text(t):
    """Chuẩn hóa văn bản theo cùng một cách ở bước huấn luyện và dự đoán."""
    t = str(t).lower().replace("’", "'")
    t = re.sub(r"http\S+|www\.\S+|<[^>]+>", " ", t)
    # Mở rộng dạng viết tắt để TF-IDF có thể giữ cụm phủ định như "not good".
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"[\d_]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_clean(path, lang="en", dedup_text=True, sample=None, seed=0, verbose=True):
    """Trả về bảng dùng để huấn luyện và số lượng đánh giá sau mỗi bước xử lý."""
    steps = {}
    df = pd.read_csv(path)
    steps["raw"] = len(df)
    df = df.dropna(subset=["Review"]).copy()
    steps["after_dropna"] = len(df)
    # Bỏ dòng trùng nguyên vẹn trước khi xét văn bản trùng giữa các khóa.
    df = df.drop_duplicates(subset=["CourseId", "Review", "Label"])
    steps["after_row_dedup"] = len(df)
    df["y"] = df["Label"].map(STAR_TO_CLASS)
    df["norm"] = df["Review"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    if dedup_text:
        # Cùng văn bản có nhiều nhãn cảm xúc thì loại toàn bộ nhóm mâu thuẫn.
        n_lab = df.groupby("norm")["y"].nunique()
        df = df[~df["norm"].isin(n_lab[n_lab > 1].index)]
        steps["after_conflict_drop"] = len(df)
        df = df.drop_duplicates(subset=["norm"])
        steps["after_text_dedup"] = len(df)
    if lang == "en":
        keep = df["Review"].map(guess_lang).isin(["en", "short", "unk"])
        df = df[keep]
        steps["after_lang_filter"] = len(df)
    df["clean"] = df["Review"].map(clean_text)
    df = df[df["clean"].str.len() > 0]
    steps["after_empty_drop"] = len(df)
    if sample and sample < len(df):
        df = df.sample(sample, random_state=seed)
        steps["after_sample"] = len(df)
    # Giữ thứ tự ổn định để row_id trong các tệp dự đoán khớp nhau.
    df = df.sort_index().reset_index(drop=True)
    steps["n_courses"] = int(df["CourseId"].nunique())
    steps["class_counts"] = {int(k): int(v) for k, v in df["y"].value_counts().sort_index().items()}
    if verbose:
        print("[data]", steps)
    return df, steps


def group_split(df, seed, n_splits=5):
    """Giữ các đánh giá cùng CourseId trong một tập và lấy một fold để kiểm thử."""
    sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(sg.split(df, df["y"], groups=df["CourseId"]))


def row_split(df, seed, n_splits=5):
    """Chia theo từng dòng để đối chiếu. Một khóa có thể xuất hiện ở cả hai tập."""
    sk = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(sk.split(df, df["y"]))


def metrics(y, p):
    # Macro-F1 cho ba lớp trọng số ngang nhau, kể cả khi một lớp hiếm trong tập.
    P, R, F, S = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"acc": accuracy_score(y, p), "macro_p": P.mean(), "macro_r": R.mean(), "macro_f1": F.mean(),
            "f1_neg": F[0], "f1_neu": F[1], "f1_pos": F[2],
            "rec_neg": R[0], "rec_neu": R[1], "rec_pos": R[2]}


def mcnemar(y, pa, pb):
    """McNemar co hieu chinh lien tuc. Tra ve (b, c, chi2, p)."""
    y, pa, pb = map(np.asarray, (y, pa, pb))
    b = int(((pa == y) & (pb != y)).sum())
    c = int(((pa != y) & (pb == y)).sum())
    if b + c == 0:
        return b, c, 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, stat, float(chi2.sf(stat, 1))
