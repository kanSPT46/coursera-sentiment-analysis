"""Đánh giá DistilBERT hoặc một bộ mã hóa tương thích trên cùng tập chia theo khóa học."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from common import LABEL_NAMES, group_split, load_clean, mcnemar, metrics


ROOT = Path(__file__).resolve().parents[1]


class DS(torch.utils.data.Dataset):
    """Chuyển đánh giá và nhãn sang dữ liệu đầu vào cho Trainer."""
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(list(texts), truncation=True, max_length=max_len)
        self.y = list(labels)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.y[i])
        return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "du_lieu" / "reviews_by_course.csv")
    ap.add_argument("--model", default="distilbert/distilbert-base-uncased")
    ap.add_argument("--lang", choices=["en", "all"], default="en")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", type=Path, default=ROOT / "ket_qua_distilbert_chay_lai")
    ap.add_argument("--freeze-encoder", action="store_true", help="chi huan luyen dau phan loai")
    ap.add_argument("--preds", default=None, help="csv test_preds_seedXX.csv cua run_experiments.py de chay McNemar")
    a = ap.parse_args()
    set_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df, _ = load_clean(a.data, lang=a.lang, sample=a.sample)
    tr_all, te = group_split(df, a.seed)
    # Tách validation theo khóa từ tập huấn luyện để chọn checkpoint theo Macro-F1.
    d_trall = df.iloc[tr_all].reset_index(drop=True)
    tr_i, va_i = next(StratifiedGroupKFold(8, shuffle=True, random_state=a.seed)
                      .split(d_trall, d_trall["y"], groups=d_trall["CourseId"]))
    d_tr, d_va, d_te = d_trall.iloc[tr_i], d_trall.iloc[va_i], df.iloc[te]
    print(f"train={len(d_tr)} val={len(d_va)} test={len(d_te)}")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3)
    if a.freeze_encoder:
        # Giữ bộ mã hóa cố định để chỉ cập nhật đầu phân loại trong phép thử thăm dò.
        model.base_model.requires_grad_(False)
        print("encoder frozen; train classification head only")
    txt = "Review"          # Dùng văn bản gốc cho tokenizer của bộ mã hóa.
    mk = lambda d: DS(d[txt].astype(str).str.strip(), d["y"], tok, a.max_len)
    ds_tr, ds_va, ds_te = mk(d_tr), mk(d_va), mk(d_te)

    counts = np.bincount(d_tr["y"], minlength=3)
    w = torch.tensor(len(d_tr) / (3 * counts), dtype=torch.float)     # w_c = n / (K * n_c)
    print("class weights:", w.tolist())

    class WTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def comp(p):
        pred = p.predictions.argmax(-1)
        return {"f1_macro": f1_score(p.label_ids, pred, average="macro"), "acc": float((pred == p.label_ids).mean())}

    args = TrainingArguments(
        output_dir=str(out / "bert_ckpt"), learning_rate=a.lr, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=64, warmup_ratio=0.1, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1_macro", save_total_limit=1, seed=a.seed,
        fp16=torch.cuda.is_available(), report_to="none", logging_steps=200)
    tr = WTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=comp)
    t0 = time.time()
    tr.train()
    fit_s = time.time() - t0
    t0 = time.time()
    pred = tr.predict(ds_te).predictions.argmax(-1)
    pred_s = time.time() - t0

    yte = d_te["y"].values
    m = metrics(yte, pred); m.update(fit_s=fit_s, pred_s=pred_s)
    rep = classification_report(yte, pred, labels=[0, 1, 2], target_names=LABEL_NAMES, digits=4, zero_division=0)
    print(rep); print({k: round(float(v), 4) for k, v in m.items()})
    model_name = Path(a.model).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", model_name)
    m = {key: float(value) for key, value in m.items()}
    m["encoder_frozen"] = a.freeze_encoder
    (out / f"transformer_{name}.txt").write_text(rep + "\n" + json.dumps(m, indent=2), encoding="utf-8")
    pd.DataFrame({"row_id": te, "y_true": yte, "transformer": pred}).to_csv(out / f"test_preds_{name}.csv", index=False)

    if a.preds:
        # McNemar cần cùng mẫu kiểm thử và nhãn tham chiếu ở cả hai tệp dự đoán.
        ref = pd.read_csv(a.preds)
        if not (np.array_equal(ref["row_id"], te) and np.array_equal(ref["y_true"], yte)):
            raise ValueError("Tập kiểm thử khác nhau. Sử dụng cùng --lang, --sample và --seed.")
        col = [c for c in ref.columns if c not in ("row_id", "y_true")]
        for c in col:
            b, cc, stat, p = mcnemar(yte, pred, ref[c].values)
            print(f"McNemar transformer vs {c}: b={b} c={cc} chi2={stat:.2f} p={p:.3g}")


if __name__ == "__main__":
    main()
