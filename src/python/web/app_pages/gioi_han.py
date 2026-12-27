from html import escape

import pandas as pd
import streamlit as st

from giao_dien import analyse, count, num, source, title
from tai_nguyen import bang, nguong, phan_tich_nhan

title("Phân tích lỗi", source("saved", "Test SR-BH 2020"))
report = phan_tich_nhan()
data = bang("mau_test.csv.gz")
threshold = nguong()
normal = data.y == 0
alert = data.prediction == 1
fp, fn = normal & alert, ~normal & ~alert
marked = normal & data.payload


def selected_table():
    groups = {"Báo nhầm (FP)": fp, "Bỏ sót (FN)": fn, "Thường có payload": marked}
    with st.container(horizontal=True, vertical_alignment="center"):
        group = st.pills("Nhóm mẫu", list(groups), default=next(iter(groups)),
                         format_func=lambda k: f"{k} · {count(groups[k].sum())}",
                         required=True, label_visibility="collapsed")
        selected = data[groups[group]]
        attack = None
        if group == "Bỏ sót (FN)":
            labels = selected.label.str.split(", ")
            attack = st.selectbox("Nhãn tấn công", sorted(labels.explode().unique()),
                                  index=None, placeholder="Tất cả nhãn tấn công",
                                  label_visibility="collapsed", width=270)
            if attack:
                selected = selected[labels.map(lambda names: attack in names)]
    selected = selected.reset_index(drop=True)
    view = pd.DataFrame({
        "Yêu cầu HTTP": selected.request.str.slice(0, 112),
        "Nhãn gốc": selected.label,
        "Điểm": selected.score,
        "Lần T*": selected.score / threshold,
        "Payload": selected.payload.map({True: "Có", False: "Không"}),
    })
    picked = st.dataframe(
        view, hide_index=True, width="stretch", height=251, row_height=35,
        selection_mode="single-row", on_select="rerun", selection_default={"selection": {"rows": [0], "columns": [], "cells": []}},
        key=f"records_{group}_{attack}",
        column_config={
            "Yêu cầu HTTP": st.column_config.TextColumn(width="large"),
            "Nhãn gốc": st.column_config.TextColumn(width="medium"),
            "Điểm": st.column_config.NumberColumn(format="%.6f", width=110),
            "Lần T*": st.column_config.NumberColumn(format="%.2f ×", width=95),
            "Payload": st.column_config.TextColumn(width=95),
        },
    )
    st.caption(f"raw_scores_split1_MSLG-CAE.npz · Test · Lần chia 1 · {count(len(view))} mẫu. "
               "Dấu hiệu payload được dò theo quy tắc riêng, không dùng để dự đoán.")
    rows = picked.selection.rows
    if not rows:
        st.info("Chọn một dòng để xem lỗi tái tạo theo ký tự.")
        return
    case = selected.iloc[rows[0]]
    decision = "Bất thường" if case.prediction else "Bình thường"
    style = "abnormal" if case.prediction else "regular"
    st.html(f'<div class="case"><b>Mẫu #{int(case.id)}</b><span class="{style}">{decision}</span>'
            f'<span>Điểm <b>{num(case.score, 6)}</b></span><span>T* <b>{num(threshold, 6)}</b></span>'
            f'<span>So với ngưỡng <b>{num(case.score / threshold, 2)} ×</b></span></div>')
    analyse(case.request, case.label, saved_score=case.score)


def dataset_labels():
    totals = report["toan_bo_du_lieu"]
    auc = report["auroc_mslg"]
    st.markdown("#### Mẫu thường có dấu hiệu payload")
    a, b, c = st.columns(3)
    a.metric("Tỷ lệ trong lớp thường", num(totals["ti_le_normal_co_payload"] * 100, 2) + "%", border=True)
    b.metric("AUROC theo nhãn gốc", num(auc["nhan_goc"]["mean"]), border=True)
    c.metric("AUROC nếu đổi nhãn", num(auc["coi_normal_co_payload_la_tan_cong"]["mean"]), border=True)
    st.write(f"Sau làm sạch, {count(totals['normal_co_payload'])} trong {count(totals['normal'])} "
             "yêu cầu mang nhãn thường có chuỗi khớp với quy tắc dò payload. "
             "Một chuỗi khớp chưa đủ để kết luận yêu cầu đó là tấn công.")
    st.write("Khi tạm tính nhóm này là tấn công, AUROC giảm dù điểm mô hình vẫn giữ nguyên. "
             "Phép đối chiếu này cho thấy kết quả phụ thuộc vào cách gán nhãn của SR-BH 2020.")
    st.caption("phan_tich_fp_fn_results_w11_GK_02.json · Tỷ lệ lấy trên toàn bộ mẫu thường sau làm sạch. "
               "AUROC là trung bình trên Test qua 5 lần chia.")


def by_attack():
    st.markdown("#### Recall theo nhãn tấn công")
    head = ["Nhãn CAPEC", "Số mẫu TB", "MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation Forest"]
    rows = []
    items = sorted(report["recall_theo_loai"].items(), key=lambda item: item[1]["MSLG-CAE"]["recall"])
    for name, record in items:
        cells = "".join(f'<td>{num(record[m]["recall"], 3)}</td>' for m in head[2:])
        rows.append(f'<tr><td>{escape(name)}</td><td>{num(record["so_mau_test_tb"], 1)}</td>{cells}</tr>')
    st.html('<div class="table-box"><table class="result"><thead><tr>' +
            "".join(f"<th>{name}</th>" for name in head) + "</tr></thead><tbody>" +
            "".join(rows) + "</tbody></table></div>")
    st.caption("phan_tich_fp_fn_results_w11_GK_02.json · Test · Trung bình 5 lần chia. "
               "Một mẫu có thể mang nhiều nhãn. Mô hình chỉ dự đoán bình thường hoặc bất thường.")


sections = ["Tra cứu mẫu", "Giới hạn nhãn", "Recall theo loại tấn công"]
tabs = st.tabs(sections, default=sections[2] if st.query_params.get("muc") == "recall" else None,
               on_change="rerun", key="error_panels")
for tab, show in zip(tabs, (selected_table, dataset_labels, by_attack)):
    if tab.open:
        with tab:
            show()
