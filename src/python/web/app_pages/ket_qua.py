from html import escape

import streamlit as st

from giao_dien import count, distribution, icon, num, title
from tai_nguyen import METRICS, MODEL, bang, diem_tho, nguong, thong_ke

NAMES = {
    "CNN-AE": "CNN-AE",
    "CNN-AE + Gate + L_con + L_sparse": "CNN-AE + cổng + Lcon + Lsparse",
    "MS-CAE": "C1 · MS-CAE",
    "MSLG-CAE": "C2 · MS-CAE + cổng",
    "MSLG-CAE + L_con + L_sparse": "C3 · MSLG-CAE + Lcon + Lsparse",
    "MSLG_CAE + L_con + Adaptive": "C4 · C3 với trọng số thích nghi",
    "MSLG-CAE + fine-tune": "C3 · Tinh chỉnh bổ sung",
}
COLORS = ["#63aeff", "#ffbb62", "#b390ff", "#41d7bc", "#fa7793", "#cddf75"]


def select_split(key):
    return st.selectbox("Lần chia", [1, 2, 3, 4, 5], format_func=lambda n: f"Lần chia {n}",
                        key=key, label_visibility="collapsed", width=145)


def select_part(key):
    return st.segmented_control("Tập đánh giá", ["Test", "Validation"], default="Test",
                                required=True, key=key, label_visibility="collapsed")


def compare(ablation=False):
    label = "Cấu hình" if ablation else "Model"
    file = "ablation_results.csv" if ablation else "five_seed_results.csv"
    frame = bang(file)
    with st.container(horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.markdown("#### Thí nghiệm cắt bỏ" if ablation else "#### So sánh mô hình")
        part = select_part("ab_part" if ablation else "base_part")
    group = frame[frame["Tập"] == part].groupby(label, sort=False)
    metrics = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
    means, stds = group[metrics].mean(), group[metrics].std()
    best = {m: means[m].idxmin() if m == "FPR" else means[m].idxmax() for m in metrics}
    rows = []
    for name, values in means.iterrows():
        cells = []
        for metric in metrics:
            style = "best" if best[metric] == name else ""
            cells.append(f'<td class="{style}">{num(values[metric])}'
                         f'<small>± {num(stds.loc[name, metric])}</small></td>')
        focus = name == ("MSLG-CAE + L_con + L_sparse" if ablation else MODEL)
        display = NAMES[name] if ablation else name
        rows.append(f'<tr class="{"selected" if focus else ""}"><td>{escape(display)}</td>'
                    f'{"".join(cells)}</tr>')
    head = ["Cấu hình" if ablation else "Mô hình"] + metrics
    st.html('<div class="table-box"><table class="result"><thead><tr>' +
            "".join(f"<th>{name}</th>" for name in head) + "</tr></thead><tbody>" +
            "".join(rows) + "</tbody></table></div>")
    st.caption(f"{file} · {part} · Trung bình ± độ lệch chuẩn qua {frame.Split.nunique()} lần chia. "
               "Chữ đậm đánh dấu giá trị tốt nhất từng cột. FPR càng thấp càng tốt.")
    if ablation:
        st.caption("C3 dùng trọng số cố định. Tinh chỉnh là thí nghiệm bổ sung.")
    else:
        st.caption("T* được chọn riêng cho từng mô hình trên Validation để tối đa F1 với FPR ≤ 10%. "
                   "FPR trên Test có thể vượt 10%.")


def confusion(part, stats):
    matrix = ""
    for code, label in (("TN", "Đúng mẫu thường"), ("FP", "Báo nhầm"),
                        ("FN", "Bỏ sót"), ("TP", "Phát hiện đúng")):
        matrix += (f'<div class="cell {code}"><span>{code} · {label}</span>'
                   f'<b>{count(stats[code])}</b></div>')
    kpis = "".join(f'<div>{m}<b>{num(stats[m])}</b></div>'
                   for m in ("Precision", "Recall", "F1", "FPR"))
    st.html(f'<section class="panel"><div class="bar"><strong>{icon("grid")}{part}</strong>'
            f'<span class="context">Mô phỏng</span></div><div class="matrix">{matrix}</div>'
            f'<div class="values">{kpis}</div></section>')


def reset_slider():
    st.session_state.log_ratio = 1.0


def simulator():
    with st.container(horizontal=True, vertical_alignment="center"):
        split = select_split("sim_split")
        threshold = nguong(split)
        st.button("Về T*", on_click=reset_slider, icon=":material/restart_alt:")
        st.caption("Mô phỏng trên điểm thô. Kết quả chính thức vẫn dùng T* chọn trên Validation.")
    score = diem_tho(split)
    st.session_state.setdefault("log_ratio", 1.0)
    ratio = st.select_slider(
        "Ngưỡng theo thang logarit", options=[10 ** (i / 200) for i in range(-200, 441)],
        key="log_ratio", format_func=lambda n: f"{num(n, 3)} × T*",
        label_visibility="collapsed",
    )
    t = threshold * ratio
    st.markdown(f"Ngưỡng mô phỏng **{num(t, 6)}** &nbsp; · &nbsp; "
                f"T* = {num(threshold, 6)} &nbsp; · &nbsp; Thang logarit")
    panels = st.columns(2)
    for col, (part, key) in zip(panels, (("Validation", "val"), ("Test", "test"))):
        with col:
            confusion(part, thong_ke(score[f"y_{key}"], score[f"s_{key}"], t))
    st.caption(f"raw_scores_split{split}_MSLG-CAE.npz · Validation và Test · Lần chia {split}."
               " Điểm từ ngưỡng trở lên được báo bất thường.")
    distribution(t, threshold, split, marker="Ngưỡng")


def curves():
    import plotly.graph_objects as go

    with st.container(horizontal=True, vertical_alignment="center"):
        part = select_part("curve_part")
        split = select_split("curve_split")
    key = "val" if part == "Validation" else "test"
    results = bang()
    models = results[(results["Tập"] == part) & (results.Split == split)]
    raw = diem_tho(split)
    for col, kind in zip(st.columns(2), ("roc", "pr")):
        roc = kind == "roc"
        metric = "AUROC" if roc else "AUPRC"
        xlabel, ylabel = ("FPR", "Recall") if roc else ("Recall", "Precision")
        fig = go.Figure()
        for (_, row), color in zip(models.iterrows(), COLORS):
            x, y = raw[f"{key}_{row.Model}_{kind}"]
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines", name=f"{row.Model} · {num(row[metric])}",
                line=dict(color=color, width=2.8 if row.Model == MODEL else 1.8),
                hovertemplate=xlabel + " %{x:.4f}<br>" + ylabel + " %{y:.4f}<extra>%{fullData.name}</extra>",
            ))
        if roc:
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                          line=dict(color="#75859a", dash="dot", width=1))
        else:
            fig.add_hline(y=float(raw[f"y_{key}"].mean()), line_dash="dot",
                          line_color="#75859a", line_width=1)
        axes = dict(range=[0, 1.01], automargin=True, gridcolor="#263751", zeroline=False)
        fig.update_layout(
            height=410, margin=dict(l=56, r=12, t=12, b=5), paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#b7c7de"),
            xaxis=dict(title=xlabel, **axes), yaxis=dict(title=ylabel, **axes),
            legend=dict(orientation="h", y=-.22, x=0, font=dict(size=11)),
        )
        with col.container(border=True):
            st.markdown(f"**{'ROC' if roc else 'Precision–Recall'} · {metric}**")
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=kind)
    st.caption(f"raw_scores_split{split}_*.npz · {part} · Lần chia {split}. "
               "Các đường được rút gọn để hiển thị. AUROC và AUPRC (AP) tính trên toàn tập.")


def latency():
    df = bang("latency_vram_summary.csv")
    with st.container(horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.markdown("#### Độ trễ và bộ nhớ GPU")
        batch = st.segmented_control("Cỡ lô", [1, 256], default=1, required=True,
                                     format_func=lambda n: f"Lô {n}", label_visibility="collapsed")
    view = df[df.Batch == batch].copy()
    for key, label, places in (("ms_request", "ms / yêu cầu", 4),
                               ("ms_batch", "ms / lô", 4),
                               ("requests_per_second", "Yêu cầu / giây", 1),
                               ("peak_vram_mb", "VRAM đỉnh (MB)", 2)):
        view[label] = [num(m, places) + " ± " + num(d, places)
                       for m, d in zip(view[key + "_mean"], view[key + "_std"])]
    st.dataframe(view.rename(columns={"Model": "Mô hình"})[
        ["Mô hình", "ms / yêu cầu", "ms / lô", "Yêu cầu / giây", "VRAM đỉnh (MB)"]
    ], hide_index=True, width="stretch")
    st.caption("latency_vram_summary.csv · Thực nghiệm GPU · Trung bình ± độ lệch chuẩn qua 5 lần chia. "
               "Mỗi lần chia lấy trung vị 30 lượt sau 5 lượt khởi động, với đầu vào đã ở trên GPU. "
               "Ứng dụng hiện chấm từng yêu cầu trên CPU.")


title("Kết quả thực nghiệm", "MSLG-CAE &nbsp; / &nbsp; Test &nbsp; / &nbsp; Trung bình 5 lần chia")
base = bang()
scores = base[(base.Model == MODEL) & (base["Tập"] == "Test")][METRICS].mean()
with st.container(key="kpis"):
    for col, metric in zip(st.columns(len(METRICS)), METRICS):
        col.metric(metric, num(scores[metric]), border=True)
st.caption("five_seed_results.csv · SR-BH 2020 · Kết quả chính thức của MSLG-CAE")
tabs = st.tabs(["Đối sánh", "Mô phỏng ngưỡng", "ROC và PR", "Cắt bỏ", "Độ trễ và VRAM"],
               on_change="rerun", key="panels")
for tab, show in zip(tabs, (compare, simulator, curves, lambda: compare(True), latency)):
    if tab.open:
        with tab:
            show()
