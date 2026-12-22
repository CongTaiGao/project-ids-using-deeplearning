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


@st.cache_data(show_spinner=False)
def bang(name="five_seed_results.csv"):
    path = BASELINE if name == BASELINE.name else FILES / name
    return pd.read_csv(path, float_precision="round_trip")


@st.cache_data(show_spinner=False)
def diem_tho(split=1):
    with np.load(FILES / f"split{split}.npz", allow_pickle=False) as f:
        return dict(f)


@st.cache_data(show_spinner=False)
def phan_tich_nhan():
    return json.loads((FILES / "phan_tich_nhan.json").read_text(encoding="utf-8"))


def nguong(split=1):
    df = bang()
    row = df[(df.Model == MODEL) & (df.Split == split) & (df["Tập"] == "Validation")]
    return float(row["T*"].item())


@st.cache_resource(show_spinner="Đang nạp MSLG-CAE trên CPU…")
def mo_hinh():
    from python import demo

    net, vocab, limit, checkpoint = demo.nap_mo_hinh(demo.CKPT)
    threshold = demo.doc_nguong(demo.KET_QUA, int(checkpoint["split_seed"]))
    if threshold != nguong():
        raise ValueError("Ngưỡng lần chia 1 không khớp với checkpoint mặc định.")
    return net, vocab, limit, threshold


def thong_ke(y, score, threshold):
    tn, fp, fn, tp = np.bincount(2 * y + (score >= threshold), minlength=4)
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "FPR": fp / max(fp + tn, 1),
    }
