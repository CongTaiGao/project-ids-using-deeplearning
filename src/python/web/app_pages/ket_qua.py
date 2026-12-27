from html import escape
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from giao_dien import ATTACK, MARKED, NORMAL, count, distribution, icon, layout, num, plot, source, title
from tai_nguyen import METRICS, MODEL, bang, diem_tho, mat_do, nguong, thong_ke, thong_ke_rq, toa_do_tsne

NAMES = {  # tên cấu hình trong tệp kết quả → tên trong Bảng 4.7 và Bảng 4.8
    "CNN-AE": "CNN-AE",
    "CNN-AE + Gate + L_con + L_sparse": "CNN-AE + cổng + L_con + L_sparse",
    "MS-CAE": "MS-CAE",
    "MSLG-CAE": "MS-CAE + cổng",
    "MSLG-CAE + L_con + L_sparse": "MSLG-CAE + L_con + L_sparse",
    "MSLG_CAE + L_con + Adaptive": "MSLG-CAE + L_con + L_sparse + thích nghi",
    "MSLG-CAE + fine-tune": "MSLG-CAE + tinh chỉnh",
}
COLORS = ["#63aeff", "#ffbb62", "#b390ff", "#41d7bc", "#fa7793", "#cddf75"]
RQ3_NAMES = ["MS-CAE", "MS-CAE + cổng", "MSLG-CAE + L_con + L_sparse"]


def select_split(key):
    return st.selectbox("Lần chia", [1, 2, 3, 4, 5], format_func=lambda n: f"Lần chia {n}",
                        key=key, label_visibility="collapsed", width=145)


def select_part(key):
    return st.segmented_control("Tập đánh giá", ["Test", "Validation"], default="Test",
                                required=True, key=key, label_visibility="collapsed")


def p_value(metric, name, group="holm_rq1"):
    p = thong_ke_rq()[group][metric][name]
    return "p &lt; 0,001" if p < .001 else f"p = {num(p, 3)}"


def finding(text):
    st.html(f'<div class="finding">{text()}</div>')


def RQ1():
    return (f"<b>RQ1.</b> Trên tập kiểm thử, MSLG-CAE cao hơn CNN-AE, LOF và Deep SVDD có ý nghĩa thống kê ở Recall, F1 và AUROC. "
            f"Mô hình <b>chưa vượt LSTM-AE</b> (AUROC thấp hơn, {p_value('AUROC', 'LSTM-AE')}) và chưa khác biệt "
            f"có ý nghĩa với Isolation Forest (F1, {p_value('F1', 'Isolation Forest')}).")


def RQ2():
    names = list(thong_ke_rq()["holm_rq2"]["Recall"])
    gate, losses = (next(n for n in names if tag in n) for tag in ("(H1)", "(H2)"))
    return (f"<b>RQ2.</b> Trên tập kiểm thử, thêm tổ hợp L_con và L_sparse cho mức tăng rõ nhất, ở cả ba lần chia, nhưng chưa đạt ý "
            f"nghĩa thống kê sau hiệu chỉnh Holm (Recall, {p_value('Recall', losses, 'holm_rq2')}). Cổng đứng riêng "
            f"có tác động nhỏ ({p_value('Recall', gate, 'holm_rq2')}). Trọng số thích nghi làm kết quả giảm.")


def compare(ablation=False):
    label = "Cấu hình" if ablation else "Model"
    file = "ablation_results.csv" if ablation else "five_seed_results.csv"
    frame = bang(file)
    if not ablation:
        frame = pd.concat([frame, bang("hoc_mot_lop.csv")], ignore_index=True)
    with st.container(horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.html('<div class="section"><h2>' + ("Thí nghiệm cắt bỏ" if ablation else "So sánh với các mô hình khác")
                + "</h2>" + source("saved", "3 lần chia" if ablation else "5 lần chia") + "</div>")
        part = select_part("ab_part" if ablation else "base_part")
    group = frame[frame["Tập"] == part].groupby(label, sort=False)
    metrics = METRICS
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
    finding(RQ2 if ablation else RQ1)
    st.caption(f"{part} · Trung bình ± độ lệch chuẩn qua {frame.Split.nunique()} lần chia. "
               "Chữ đậm đánh dấu giá trị tốt nhất từng cột. FPR càng thấp càng tốt.")
    if ablation:
        st.caption("L_con và L_sparse luôn được bật cùng lúc nên mức tăng chỉ quy cho tổ hợp. "
                   "Tinh chỉnh là khảo sát bổ sung, có đổi cả cách chấm điểm.")
    else:
        st.caption("T* được chọn riêng cho từng mô hình trên Validation để tối đa F1 với FPR ≤ 10%. "
                   "FPR trên Test có thể vượt 10%. NeuTraL AD suy biến khi huấn luyện nên được báo cáo riêng ở mục 4.2.3.")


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


def score_density():
    import plotly.graph_objects as go

    info, data = thong_ke_rq(), mat_do()
    names = RQ3_NAMES
    st.html('<div class="section"><h2>Phân bố điểm bất thường</h2>' + source("saved", "đồ thị: lần chia 1") + "</div>")
    split_normal = st.toggle("Tách mẫu thường theo việc có chuỗi tấn công hay không")
    ymax = max(float(v.max()) for k, v in data.items() if not k.endswith("luoi")) * 1.05
    for i, (col, name, row) in enumerate(zip(st.columns(3), names, info["cau_hinh"]), 1):
        groups = [("Mẫu thường", "thuong", NORMAL)] if not split_normal else [
            ("Thường, không có chuỗi tấn công", "thuong_sach", NORMAL),
            ("Thường, có chuỗi tấn công", "thuong_payload", MARKED)]
        fig = go.Figure()
        for label, key, color in groups + [("Mẫu tấn công", "tan_cong", ATTACK)]:
            fig.add_scatter(x=data[f"{i}_luoi"], y=data[f"{i}_{key}"], name=label, mode="lines", fill="tozeroy",
                            line=dict(color=color, width=2), opacity=.8,
                            hovertemplate="Điểm %{x:.2f}<br>Mật độ %{y:.3f}<extra>%{fullData.name}</extra>")
        fig.add_vline(x=row["nguong"], line=dict(color="#eef4ff", dash="dash", width=1.5),
                      annotation=dict(text="T*", font_size=15, yanchor="top"))
        layout(fig, 300, "Điểm chuẩn hóa, thang log có dấu", "Mật độ")
        fig.update_yaxes(range=[0, ymax])
        fig.update_layout(legend=dict(orientation="h", y=-.32, x=0, font_size=13))
        with col.container(border=True):
            st.markdown(f"**{name}** · OVL {num(row['lan_chia_1']['ovl_test'], 3)}")
            plot(fig, f"kde_{i}")
    # AUROC và Recall lấy từ bảng cắt bỏ để trùng Bảng 4.17; OVL lấy từ thống kê mật độ.
    table = bang("ablation_results.csv")
    table = table[table["Tập"] == "Test"].groupby("Cấu hình")[["AUROC", "Recall"]].mean()
    keys = {v: k for k, v in NAMES.items()}
    rows = "".join(
        f'<tr class="{"selected" if name == names[-1] else ""}"><td>{name}</td>'
        f'<td>{num(table.AUROC[keys[name]])}</td><td>{num(row["ba_lan_chia"]["ovl_test"], 3)}</td>'
        f'<td>{num(table.Recall[keys[name]])}</td></tr>'
        for name, row in zip(names, info["cau_hinh"]))
    st.html('<div class="table-box"><table class="result"><thead><tr><th>Trung bình 3 lần chia, Test</th><th>AUROC</th>'
            f"<th>OVL</th><th>Recall</th></tr></thead><tbody>{rows}</tbody></table></div>")
    ovl = info["so_sanh"]["ovl_test"]
    st.html(f'<div class="finding"><b>RQ3.</b> Tổ hợp mất mát làm hai lớp bớt chồng lấn: OVL giảm từ {num(ovl["C2"], 3)} '
            f'xuống {num(ovl["C3"], 3)} (p = {num(ovl["p_ttest"], 3)}, chưa hiệu chỉnh). Phần cải thiện nằm ở các mẫu gần ngưỡng, '
            'trong khi t-SNE chưa cho thấy hai lớp tách rõ.</div>')
    st.caption("OVL là phần diện tích chồng lấn của hai mật độ, càng thấp càng tách biệt. Mỗi cấu hình có trục hoành riêng, "
               "chuẩn hóa theo mẫu thường của tập xác thực.")


def tsne():
    import plotly.graph_objects as go

    try:
        ids, y, xy = toa_do_tsne()
    except (OSError, BadZipFile, KeyError, ValueError):
        st.warning("Không thể hiển thị t-SNE vì thiếu dữ liệu hoặc dữ liệu không khớp với tập Test lần chia 1.")
        return
    st.html('<div class="section"><h2>Biểu diễn ẩn chiếu bằng t-SNE</h2>'
            + source("saved", f"lần chia 1, {count(len(y))} mẫu Test") + "</div>")
    for i, (col, name, points) in enumerate(zip(st.columns(3), RQ3_NAMES, xy), 1):
        fig = go.Figure()
        for group, label, color in ((1, "Tấn công", ATTACK), (0, "Thường", NORMAL)):
            mask = y == group
            fig.add_scatter(
                x=points[mask, 0], y=points[mask, 1], customdata=ids[mask],
                mode="markers", marker=dict(size=5, opacity=.65, color=color, line_width=0),
                name=f"{label} · {count(mask.sum())}", legendrank=group,
                hovertemplate=label + " · Chỉ số Test %{customdata}<br>"
                              "t-SNE 1: %{x:.2f}<br>t-SNE 2: %{y:.2f}<extra></extra>",
            )
        layout(fig, 350, "t-SNE 1", "t-SNE 2")
        fig.update_layout(legend=dict(orientation="h", y=-.24, x=0, font_size=13))
        with col.container(border=True):
            st.markdown(f"**{name}**")
            plot(fig, f"tsne_{i}")
    st.caption("Ba biểu đồ dùng cùng các mẫu Test. Mỗi cấu hình được chiếu riêng nên chỉ so sánh khoảng cách "
               "trong từng biểu đồ. Nhấn vào chú giải để ẩn hoặc hiện từng nhóm mẫu.")


def rq3():
    score_density()
    tsne()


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
    st.caption(f"Validation và Test · Lần chia {split}."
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
            separators=",.", height=410, margin=dict(l=56, r=12, t=12, b=5), paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c3d1e6", size=14),
            xaxis=dict(title=xlabel, **axes), yaxis=dict(title=ylabel, **axes),
            legend=dict(orientation="h", y=-.22, x=0, font=dict(size=13)),
        )
        with col.container(border=True):
            st.markdown(f"**{'ROC' if roc else 'Precision–Recall'} · {metric}**")
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=kind)
    st.caption(f"{part} · Lần chia {split}. "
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
    st.caption("Thực nghiệm GPU · Trung bình ± độ lệch chuẩn qua 5 lần chia. "
               "Mỗi lần chia lấy trung vị 30 lượt sau 5 lượt khởi động, với đầu vào đã ở trên GPU. "
               "Ứng dụng hiện chấm từng yêu cầu trên CPU.")


title("Kết quả thực nghiệm", source("saved", "số liệu của báo cáo"))
base = bang()
scores = base[(base.Model == MODEL) & (base["Tập"] == "Test")][METRICS].mean()
with st.container(key="kpis"):
    for col, metric in zip(st.columns(len(METRICS)), METRICS):
        col.metric(metric, num(scores[metric]), border=True)
st.caption("MSLG-CAE trên tập kiểm thử SR-BH 2020, trung bình 5 lần chia.")
tabs = st.tabs(["RQ1 · Đối sánh", "RQ2 · Cắt bỏ", "RQ3 · Phân bố điểm và t-SNE", "ROC và PR", "Mô phỏng ngưỡng",
                "Độ trễ và VRAM"],
               on_change="rerun", key="panels")
for tab, show in zip(tabs, (compare, lambda: compare(True), rq3, curves, simulator, latency)):
    if tab.open:
        with tab:
            show()
