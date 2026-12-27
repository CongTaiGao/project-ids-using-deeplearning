"""Tạo dữ liệu ngoại tuyến cho phần RQ1 (học một lớp), RQ3 và nhóm mẫu dự đoán đúng.

Chỉ đọc điểm thô đã lưu, không chạy lại mô hình. Mọi con số được đối chiếu với tệp thống kê
mà báo cáo sử dụng trước khi ghi. Chạy lại khi đổi lượt thực nghiệm:

    python src/python/web/chuan_bi_minh_hoa.py
"""

import json
import os
import sys
from pathlib import Path
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd

WEB = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("IDS_ROOT") or WEB.parents[2]).resolve()
sys.path[:0] = [str(WEB.parents[1]), str(ROOT / "src/python/week12"), str(ROOT / "src/python/week11")]
from kde_anomaly_score import PAYLOAD, co_payload_theo_id, mat_do
from kde_loss_thuan_va_ket_hop import CAU_HINH, do_mot
from python import data, demo

OUTPUT = WEB / "du_lieu"
LOGS = ROOT / "docs/logs"
RUN = LOGS / "week11/results/sv1_results/results_w11_GK_02"
ABLATION = LOGS / "week11/results/sv1_results/results_w11_GK_01"
SOTA = LOGS / "week12/results/sv1_results/SOTA_SV2_MemAE_DeepSVDD_5seeds/sota_results.csv"
STATS = ROOT / "src/python/week12/ket_qua"
METRICS = ["Precision", "Recall", "F1", "AUROC", "AUPRC", "FPR"]
MOI_NHOM = 150


def check(ok, message):
    if not ok:
        raise ValueError(message)


def doc(name):
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def hoc_mot_lop():
    """Deep SVDD và MemAE: Bảng 4.4 và Bảng 4.5."""
    df = pd.read_csv(SOTA, float_precision="round_trip")
    df = df[df.Model.isin(["Deep SVDD", "MemAE"])]
    check((df.groupby(["Model", "Tập"]).Split.nunique() == 5).all(), "Thiếu lần chia")
    saved = doc("doi_chung_sota.json")["bang"]
    for (model, part), rows in df.groupby(["Model", "Tập"]):
        for m in METRICS:
            ref = saved[part][model][m]
            check(np.allclose([rows[m].mean(), rows[m].std()], [ref["mean"], ref["std"]]),
                  f"{model} / {part} / {m} khác số liệu báo cáo")
    df[["Model", "Split", "Tập", *METRICS]].to_csv(OUTPUT / "hoc_mot_lop.csv", index=False)
    print("Deep SVDD và MemAE khớp Bảng 4.4 và Bảng 4.5.")


def rq3():
    """Mật độ điểm ở lần chia 1 (Hình 4.7–4.11) và thống kê ba lần chia (Bảng 4.17)."""
    saved = doc("kde_loss_thuan_va_ket_hop.json")
    curves, info = {}, {"cau_hinh": [], "so_sanh": saved["so_sanh_C2_C3"]}
    for i, (name, file) in enumerate(CAU_HINH.items(), 1):
        with np.load(ABLATION / f"raw_scores_ablation_split1_{file}.npz") as f:
            raw = dict(f)
        stat, (v, y, t, grid, normal, attack, _, _) = do_mot(raw)
        ref = saved["cau_hinh"][name]
        for key, value in stat.items():
            check(np.isclose(value, ref["tung_split"][0][key], rtol=1e-6), f"{name} / {key} khác báo cáo")
        marked, idx = np.zeros(len(y), bool), np.flatnonzero(y == 0)
        marked[idx] = co_payload_theo_id(raw["test_ids"][idx], y[idx])
        curves |= {f"{i}_luoi": grid, f"{i}_thuong": normal, f"{i}_tan_cong": attack,
                   f"{i}_thuong_sach": mat_do(v[(y == 0) & ~marked], grid),
                   f"{i}_thuong_payload": mat_do(v[(y == 0) & marked], grid)}
        above = {k: float((v[m] >= t).mean()) for k, m in
                 (("sach", (y == 0) & ~marked), ("payload", (y == 0) & marked))}
        info["cau_hinh"].append({"nguong": float(t), "lan_chia_1": stat, "ba_lan_chia": ref["trung_binh"],
                                 "vuot_nguong": above, "tep": file})
    np.savez_compressed(OUTPUT / "rq3_mat_do.npz", **{k: v.astype("float32") for k, v in curves.items()})
    holm = doc("doi_chung_sota.json")["holm_8"]
    info["holm_rq1"] = {m: {k: v["p_holm"] for k, v in holm[m].items()} for m in holm}
    info["holm_rq2"] = {m: {k: v["p_holm"] for k, v in rows.items()}
                        for m, rows in doc("hieu_chinh_holm.json")["cat_bo"].items()}
    (OUTPUT / "thong_ke_rq.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Mật độ điểm và OVL của ba cấu hình khớp số liệu báo cáo.")


def mau_dung():
    """Lấy ngẫu nhiên có hạt giống các mẫu Test lần chia 1 được dự đoán đúng (TP, TN)."""
    requests = data.prep_web(data.find_csv(ROOT / "datasets"))
    with np.load(RUN / "raw_scores_split1_MSLG-CAE.npz") as raw:
        ids, s, y = raw["test_ids"], raw["s_test"], raw["y_test"]
    test = requests.iloc[ids]
    check(np.array_equal(test["000 - Normal"].eq(0).to_numpy(), y), "Sai nhãn theo test_ids")
    old = pd.read_csv(OUTPUT / "mau_test.csv.gz", float_precision="round_trip").set_index("id")
    text = pd.Series(test.normalized_request.to_numpy(), index=ids)
    check((text[old.index] == old.request).all(), "Chuỗi không khớp mau_test.csv.gz")
    pred = s >= demo.doc_nguong(demo.KET_QUA, 986923)
    rng = np.random.default_rng(986923)
    pick = np.sort(np.concatenate([
        rng.choice(np.flatnonzero((y == k) & (pred == k) & ~np.isin(ids, old.index)), MOI_NHOM, replace=False)
        for k in (0, 1)]))
    labels = [c for c in test if " - " in c]
    names = np.array([c.split(" - ", 1)[1] for c in labels])
    rows = text.iloc[pick].to_numpy()
    pd.DataFrame({
        "id": ids[pick], "request": rows, "score": s[pick].astype(float),
        "label": [", ".join(names[m]) for m in test.iloc[pick][labels].to_numpy(bool)],
        "payload": [bool(PAYLOAD.search(unquote_plus(unquote_plus(r)))) for r in rows],
        "y": y[pick], "prediction": pred[pick].astype(int),
    }).to_csv(OUTPUT / "mau_dung.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Đã lưu {MOI_NHOM} mẫu TP và {MOI_NHOM} mẫu TN.")


if __name__ == "__main__":
    hoc_mot_lop()
    rq3()
    mau_dung()
