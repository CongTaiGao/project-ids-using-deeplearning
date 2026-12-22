"""Tạo dữ liệu xem ngoại tuyến từ kết quả đã lưu. Chỉ chạy lại khi đổi lượt thực nghiệm."""

import json
import os
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

WEB = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("IDS_ROOT") or WEB.parents[2]).resolve()
sys.path.insert(0, str(WEB.parents[1]))
from python import data, demo
from pythonsv2w12.sv2_phan_tich_fp_fn import PAYLOAD

OUTPUT = WEB / "du_lieu"
RESULTS = ROOT / "docs/results"
RUN = RESULTS / "SHARED_SPLITS_20261108_225132_749707"
ABLATION = RESULTS / "SHARED_SPLITS_20261108_174729_560657/ablation_results.csv"
SUMMARY = ROOT / "src/pythonsv2w12/ket_qua/phan_tich_fp_fn_results_w11_GK_02.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def curve(x, y):
    """Rút gọn tọa độ vẽ, giữ các điểm đầu/cuối. Chỉ số tính trên toàn tập."""
    idx = np.linspace(0, len(x) - 1, min(len(x), 900), dtype=int)
    return np.array([x[idx], y[idx]], dtype=np.float32)


def export_scores(baseline):
    for split, rows in baseline.groupby("Split"):
        pack = {}
        for name, pair in rows.groupby("Model"):
            file = RUN / f"raw_scores_split{split}_{name.replace(' ', '_')}.npz"
            with np.load(file) as raw:
                threshold = pair.loc[pair["Tập"] == "Validation", "T*"].item()
                for part, key in (("Validation", "val"), ("Test", "test")):
                    row = pair.loc[pair["Tập"] == part].iloc[0]
                    s, y = raw["s_" + key], raw["y_" + key]
                    tn, fp, fn, tp = np.bincount(2 * y + (s >= threshold), minlength=4)
                    check([tn, fp, fn, tp] == row[["TN", "FP", "FN", "TP"]].tolist(),
                          f"Ma trận không khớp {file} / {part}")
                    check(np.allclose([roc_auc_score(y, s), average_precision_score(y, s)],
                                      [row.AUROC, row.AUPRC]), f"AUC không khớp {file} / {part}")
                    fpr, tpr, _ = roc_curve(y, s)
                    precision, recall, _ = precision_recall_curve(y, s)
                    pack[f"{key}_{name}_roc"] = curve(fpr, tpr)
                    pack[f"{key}_{name}_pr"] = curve(recall[::-1], precision[::-1])
                    if name == "MSLG-CAE":
                        pack["s_" + key] = s
                        pack["y_" + key] = y.astype("uint8")
        np.savez_compressed(OUTPUT / f"split{split}.npz", **pack)
        print(f"Lần chia {split} đã khớp Validation và Test của {rows.Model.nunique()} mô hình.")


def export_cases(baseline):
    # Dùng đúng chuỗi đã giải mã ở bước rà nhãn của tuần 12 để đối chiếu payload.
    processed = ROOT / "datasets/processed"
    vocab = json.loads((processed / "char_to_index.json").read_text(encoding="utf-8"))
    with np.load(processed / "char_level_dataset.npz") as dataset:
        encoded = dataset["X"]
        labels = dataset["y_binary"]
    report = json.loads(SUMMARY.read_text(encoding="utf-8"))
    requests = data.prep_web(data.find_csv(ROOT / "datasets"))
    check(len(requests) == len(labels), "Khác số dòng sau làm sạch")
    with np.load(RUN / "raw_scores_split1_MSLG-CAE.npz") as raw:
        idx, s, y = raw["test_ids"], raw["s_test"], raw["y_test"]
    check(np.array_equal(y, labels[idx]), "Sai nhãn theo test_ids")
    check(np.array_equal(requests["000 - Normal"].eq(0).to_numpy(), labels),
          "Nhãn khác dữ liệu đã xử lý")
    test = requests.iloc[idx]
    text = test.normalized_request.to_numpy()
    check(np.array_equal(data.encode_matrix(text, vocab, encoded.shape[1]), encoded[idx]),
          "Mã ký tự không khớp khi ghép test_ids")
    lookup = [""] * (max(vocab.values()) + 1)
    for char, ident in vocab.items():
        if len(char) == 1:
            lookup[ident] = char

    def marked(row):
        decoded = "".join(map(lookup.__getitem__, row))
        return bool(PAYLOAD.search(unquote_plus(unquote_plus(decoded))))

    payload = np.array([marked(row) for row in encoded[idx]])
    seed = int(baseline.loc[baseline.Split == 1, "Split Seed"].iloc[0])
    threshold = demo.doc_nguong(demo.KET_QUA, seed)
    pred = s >= threshold
    keep = (pred != y) | ((y == 0) & payload)
    label_names = [c for c in test if " - " in c]
    flags = test[label_names].to_numpy(dtype=bool)
    names = np.array([c.split(" - ", 1)[1] for c in label_names])
    frame = pd.DataFrame({
        "id": idx[keep], "request": text[keep], "score": s[keep].astype(float),
        "label": [", ".join(names[mask]) for mask in flags[keep]],
        "payload": payload[keep], "y": y[keep], "prediction": pred[keep].astype(int),
    })
    check({demo.chuan_hoa(t) for t, _ in demo.MAU}.issubset(set(text)),
          "Mẫu có sẵn không thuộc Test lần chia 1")
    check(np.isclose(report["auroc_mslg"]["nhan_goc"]["mean"],
                     baseline.query('Model == "MSLG-CAE" and Tập == "Test"').AUROC.mean()),
          "Sai kết quả phân tích nhãn")
    frame.to_csv(OUTPUT / "mau_test.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    fields = ["toan_bo_du_lieu", "auroc_mslg", "recall_theo_loai", "nguon_diem_tho"]
    (OUTPUT / "phan_tich_nhan.json").write_text(
        json.dumps({k: report[k] for k in fields}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu {len(frame)} mẫu riêng biệt gồm FP, FN và mẫu thường có dấu hiệu payload.")


def main():
    OUTPUT.mkdir(exist_ok=True)
    check(demo.KET_QUA.read_bytes() == (RUN / "five_seed_results.csv").read_bytes(),
          "Kết quả mặc định khác lượt chạy đã chọn")
    baseline = pd.read_csv(demo.KET_QUA, float_precision="round_trip")
    check(baseline.groupby(["Split", "Model", "Tập"]).ngroups == len(baseline) == 60,
          "Thiếu dữ liệu đối sánh")
    export_scores(baseline)
    check(ABLATION.read_bytes() == (RUN / ABLATION.name).read_bytes(),
          "Hai bảng cắt bỏ không khớp")
    ab = pd.read_csv(ABLATION)
    check(ab.groupby(["Split", "Cấu hình", "Tập"]).ngroups == len(ab) == 42,
          "Thiếu dữ liệu cắt bỏ")
    shutil.copyfile(ABLATION, OUTPUT / ABLATION.name)
    latency = RESULTS / "table_4_16_latency_vram/latency_vram_summary.csv"
    shutil.copyfile(latency, OUTPUT / latency.name)
    export_cases(baseline)


if __name__ == "__main__":
    main()
