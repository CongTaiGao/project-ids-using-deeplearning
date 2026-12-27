"""Tài nguyên dùng chung. Các truy vấn của người dùng chỉ ở trong phiên hiện tại."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

WEB = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("IDS_ROOT") or WEB.parents[2]).resolve()
if str(WEB.parents[1]) not in sys.path:
    sys.path.insert(0, str(WEB.parents[1]))

FILES = WEB / "du_lieu"
BASELINE = ROOT / "models/default/five_seed_results.csv"
METRICS = ["Precision", "Recall", "F1", "AUROC", "AUPRC", "FPR"]
MODEL = "MSLG-CAE"
SAMPLES = ["Mẫu thường", "Mẫu thường dài", "SQL Injection", "OS Command Injection",
           "HTTP Response Splitting", "SQLi bị bỏ sót", "Thường có payload"]


@st.cache_data(show_spinner=False)
def bang(name="five_seed_results.csv"):
    path = BASELINE if name == BASELINE.name else FILES / name
    return pd.read_csv(path, float_precision="round_trip")


def ket_qua_test():
    """Chỉ số Test trung bình của mô hình chính và số lần chia."""
    df = bang()
    test = df[(df.Model == MODEL) & (df["Tập"] == "Test")]
    return test[METRICS].mean(), test.Split.nunique()


@st.cache_data(show_spinner=False)
def diem_tho(split=1):
    with np.load(FILES / f"split{split}.npz", allow_pickle=False) as f:
        return dict(f)


@st.cache_data(show_spinner=False)
def phan_tich_nhan():
    return json.loads((FILES / "phan_tich_nhan.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def thong_ke_rq():
    return json.loads((FILES / "thong_ke_rq.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def mat_do():
    with np.load(FILES / "rq3_mat_do.npz", allow_pickle=False) as f:
        return dict(f)


@st.cache_data(show_spinner=False)
def toa_do_tsne():
    """Dùng tọa độ đã xuất, hoặc chiếu lại một lần từ các vector của báo cáo."""
    path = FILES / "rq3_tsne.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
    else:
        from python.plot_tsne import load_latents, project_latents

        latent = ROOT / "docs/report/figures/tsne_latent_split1_seed986923.npz"
        with st.spinner("Đang chiếu t-SNE cho ba cấu hình…"):
            data = project_latents(*load_latents(latent))

    ids, y, xy = data["ids"], data["y"], data["xy"]
    # ids là vị trí trong tập Test, không phải số dòng của CSV gốc.
    test = diem_tho(1)["y_test"]
    if (int(data["split"]) != 1 or int(data["split_seed"]) != 986923
            or ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(ids) == 0 or ids.min() < 0 or ids.max() >= len(test)
            or not np.array_equal(test[ids], y)
            or xy.shape != (3, len(ids), 2) or not np.isfinite(xy).all()):
        raise ValueError("Dữ liệu t-SNE không khớp với tập Test lần chia 1.")
    return ids, y, xy


def nguong(split=1):
    df = bang()
    row = df[(df.Model == MODEL) & (df.Split == split) & (df["Tập"] == "Validation")]
    return float(row["T*"].item())


@st.cache_resource(show_spinner="Đang nạp MSLG-CAE trên CPU…")
def nap():
    from python import demo

    net, vocab, limit, checkpoint = demo.nap_mo_hinh(demo.CKPT)
    threshold = demo.doc_nguong(demo.KET_QUA, int(checkpoint["split_seed"]))
    if threshold != nguong():
        raise ValueError("Ngưỡng lần chia 1 không khớp với checkpoint mặc định.")
    return net, vocab, limit, threshold, checkpoint


def mo_hinh():
    return nap()[:4]


def thong_tin():
    """Thông số thật của checkpoint đang dùng, để hiển thị trên trang tổng quan."""
    net, vocab, limit, threshold, checkpoint = nap()
    return {
        "vocab": len(vocab), "limit": limit, "threshold": threshold,
        "epoch": int(checkpoint["epoch"]), "seed": int(checkpoint["split_seed"]),
        "params": sum(p.numel() for p in net.parameters()), "config": checkpoint["config"],
        "train": len(checkpoint["preprocess"]["ids"][0]),
        "latent": net.encoder[0].out_channels, "width": net.embedding.embedding_dim,
        "kernels": net.kernels, "branch": net.branch_channels[0],
        "fraction": net.score_top_fraction, "temperature": net.score_temperature,
        "power": net.score_error_power, "length_power": net.score_length_power,
    }


@st.cache_data(show_spinner=False, max_entries=64)
def vet(text):
    """Một lượt suy luận kèm giá trị trung gian. Chuỗi đầu vào phải đã chuẩn hóa."""
    from ben_trong import theo_doi

    net, vocab, limit, _ = mo_hinh()
    return theo_doi(net, vocab, limit, text)


@st.cache_data(show_spinner=False)
def mau_theo_nhom():
    """Mẫu Test lần chia 1: FP và FN lấy đủ, TP và TN là 150 mẫu ngẫu nhiên mỗi nhóm."""
    df = pd.concat([bang("mau_dung.csv.gz"), bang("mau_test.csv.gz")], ignore_index=True)
    # Mẫu thường có payload nhưng được đoán đúng nằm ở trang Phân tích lỗi.
    kind = np.select([(df.y == 1) & (df.prediction == 1), (df.y == 0) & (df.prediction == 1),
                      (df.y == 1) & (df.prediction == 0)], ["TP", "FP", "FN"], "TN")
    df["kind"] = np.where((kind == "TN") & (df.index >= len(bang("mau_dung.csv.gz"))), "", kind)
    return {k: rows.reset_index(drop=True) for k, rows in df.groupby("kind") if k}


def thong_ke(y, score, threshold):
    tn, fp, fn, tp = np.bincount(2 * y + (score >= threshold), minlength=4)
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "FPR": fp / max(fp + tn, 1),
    }
