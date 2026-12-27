from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from giao_dien import (MARKED, NORMAL, distribution, heading, layout, num, plot, source, title,
                       visible)
from python import demo
from tai_nguyen import mo_hinh, thong_tin, vet

STAGES = ["1 · Mã hóa ký tự", "2 · CNN đa tỉ lệ", "3 · Biểu diễn ẩn và cổng", "4 · Tái tạo và lỗi", "5 · Điểm và kết luận"]
SAMPLES = ["Mẫu thường", "Mẫu thường dài", "SQL Injection", "OS Command Injection",
           "HTTP Response Splitting", "SQLi bị bỏ sót", "Thường có payload"]
CURRENT = "Yêu cầu ở trang Phát hiện"
BLUES = [[0, "#0d182a"], [.25, "#17406f"], [.6, "#2f7fd6"], [1, "#cfe5ff"]]
DIVERGING = [[0, "#e0596f"], [.5, "#1a2536"], [1, "#3f8ff0"]]
state = st.session_state


def move(delta):
    state.stage = STAGES[STAGES.index(state.stage) + delta]


def facts(*pairs):
    st.html('<div class="facts">' + "".join(f"<div>{name}<b>{value}</b></div>" for name, value in pairs) + "</div>")


def explain(text):
    st.html(f'<p class="explain">{text}</p>')


def matrix(data, key, *, colors=BLUES, top=None, mid=None, ylabel="Kênh", height=300, step=1):
    fig = go.Figure(go.Heatmap(
        z=np.round(data, 4), x=np.arange(data.shape[1]) * step + 1, y=np.arange(data.shape[0]) + 1, zmid=mid, zmin=None if top is None else (-top if mid == 0 else 0), zmax=top,
        colorscale=colors, colorbar=dict(thickness=10, outlinewidth=0, tickfont_size=12),
        hovertemplate=ylabel + " %{y} · vị trí %{x}<br>Giá trị %{z}<extra></extra>"))
    plot(layout(fig, height, "Vị trí trong chuỗi" if step == 1 else f"Vị trí trong chuỗi (bước {step})", ylabel, t=0), key)


def encoding(t, info, names):
    heading("Mỗi ký tự được đổi thành một mã số", "live")
    explain("Mạng nơ-ron chỉ xử lý được số. Từ điển học từ mẫu thường đổi từng ký tự thành một mã. "
            "Ký tự lạ nhận mã UNK, phần trống ở cuối nhận mã PAD.")
    unknown = int((t.ids[:t.length] == 1).sum())
    facts(("Độ dài chuỗi", len(t.text)), ("Ký tự được đọc", f"{t.length} / {info['limit']}"),
          ("Ô đệm PAD", info["limit"] - t.length), ("Ký tự lạ UNK", unknown),
          ("Bị cắt ở cuối", max(len(t.text) - info["limit"], 0)))
    html = []
    for i, code in enumerate(t.ids):
        css = "pad" if code == 0 else "unk" if code == 1 else ""
        char = "PAD" if code == 0 else visible(t.text[i])
        html.append(f'<span class="{css}" title="Vị trí {i + 1}">{escape(char)}<small>{code}</small></span>')
    st.html('<div class="cells coded">' + "".join(html) + "</div>")
    st.caption("Hàng trên là ký tự, hàng dưới là mã số. Dấu ␣ là khoảng trắng.")


def branches(t, info, names):
    heading("Ba nhánh tích chập đọc chuỗi ở ba độ rộng khác nhau", "live")
    explain("Mỗi mã số trước hết thành một véc-tơ 32 số. Ba nhánh sau đó cùng trượt trên chuỗi: "
            "nhánh hẹp nhìn vài ký tự liền nhau, nhánh rộng nhìn cả cụm dài hơn.")
    center = st.slider("Vị trí tâm của cửa sổ", 1, t.length, min(int(t.top[0]) // 2 * 2 + 1, t.length), 2,
                       key=f"center_{hash(t.text)}")
    windows = []
    for kernel in info["kernels"]:
        lo, hi = center - 1 - kernel // 2, center - 1 + kernel // 2
        text = "".join(visible(t.text[i]) if 0 <= i < t.length else "·" for i in range(lo, hi + 1))
        windows.append(f'<div><span>Nhân {kernel}</span><code>{escape(text)}</code></div>')
    st.html('<div class="windows">' + "".join(windows) + "</div>")
    top = float(np.quantile(np.concatenate([b.ravel() for b in t.branches]), .995))
    for col, kernel, data in zip(st.columns(3), info["kernels"], t.branches):
        with col:
            st.markdown(f"**Nhánh nhân {kernel}** · {data.shape[0]} × {data.shape[1]}")
            matrix(data, f"branch_{kernel}", top=top, height=250, step=2)
    st.caption(f"Màu sáng là kênh phản ứng mạnh. Ba hình dùng chung thang màu, cắt ở phân vị 99,5% ({num(top, 2)}). "
               f"Từ vị trí {t.length + 1} trở đi là phần đệm. Ghép ba nhánh được "
               f"{sum(b.shape[0] for b in t.branches)} × {t.branches[0].shape[1]}.")
    with st.expander(f"Ma trận nhúng ký tự {t.embedding.shape[0]} × {t.embedding.shape[1]}"):
        matrix(t.embedding, "embedding", colors=DIVERGING, mid=0, top=float(np.abs(t.embedding).max()),
               ylabel="Chiều", height=280)


def latent(t, info, names):
    heading("Nén thành biểu diễn ẩn, rồi cổng chỉnh độ mạnh từng kênh", "live")
    explain("Một lớp tích chập nén ba nhánh còn 69 kênh. Cổng tính cho mỗi kênh một hệ số từ 0 đến 1 rồi nhân vào: "
            "gần 1 là giữ lại, gần 0 là gần như tắt.")
    top = float(t.latent.max())
    left, middle, right = st.columns([5, 3, 5])
    with left:
        st.markdown(f"**Trước cổng, Z** · {t.latent.shape[0]} × {t.latent.shape[1]}")
        matrix(t.latent, "latent", top=top, height=350, step=4)
    with middle:
        st.markdown(f"**Hệ số cổng g** · {len(t.gate)}")
        fig = go.Figure(go.Bar(x=t.gate, y=np.arange(len(t.gate)) + 1, orientation="h", marker_color=NORMAL,
                               hovertemplate="Kênh %{y}<br>g = %{x:.4f}<extra></extra>"))
        layout(fig, 350, "g", "Kênh", t=0)
        fig.update_xaxes(range=[0, 1])
        fig.update_yaxes(range=[.5, len(t.gate) + .5], showgrid=False)
        plot(fig, "gate")
    with right:
        st.markdown(f"**Sau cổng, Z̃ = g × Z** · {t.gated.shape[0]} × {t.gated.shape[1]}")
        matrix(t.gated, "gated", top=top, height=350, step=4)
    st.caption(f"Hai ma trận dùng chung thang màu. g nhỏ nhất {num(float(t.gate.min()), 3)}, trung bình "
               f"{num(float(t.gate.mean()), 3)}, lớn nhất {num(float(t.gate.max()), 3)}. "
               "Hệ số cổng cho biết mạng dùng kênh nào nhiều hơn, không chỉ ra vị trí hay loại tấn công.")


def reconstruction(t, info, names):
    heading("Bộ giải mã đoán lại chuỗi, sau đó so với chuỗi gốc", "live")
    explain("Mạng chỉ học từ yêu cầu bình thường nên thường tái tạo tốt những mẫu quen. "
            "Ký tự nào mạng ít tin tưởng thì lỗi tái tạo cao, kể cả khi vẫn đoán đúng ký tự.")
    original = [visible(c) for c in t.text[:t.length]]
    guess = [visible(names[i]) for i in t.output]
    pairs = "".join(
        f'<span class="{"miss" if a != b else ""}" title="Vị trí {i + 1} · lỗi {num(float(t.errors[i]))}">'
        f"{escape(original[i])}<small>{escape(guess[i])}</small></span>"
        for i, (a, b) in enumerate(zip(t.ids, t.output)))
    wrong = int((t.output != t.ids[:t.length]).sum())
    st.html(f'<div class="cells coded pairs">{pairs}</div>')
    st.caption(f"Hàng trên là chuỗi gốc, hàng dưới là chuỗi tái tạo. {wrong} / {t.length} ký tự khác chuỗi gốc, được tô vàng.")
    chosen = np.isin(np.arange(t.length), t.top)
    fig = go.Figure()
    for mask, name, color in ((~chosen, "Không dùng để tính điểm", "#5f7391"),
                              (chosen, f"{len(t.top)} lỗi lớn nhất, dùng để tính điểm", MARKED)):
        where = np.flatnonzero(mask)
        fig.add_bar(x=where + 1, y=t.errors[where], name=name, marker_color=color,
                    customdata=[original[i] for i in where],
                    hovertemplate="Vị trí %{x} · ký tự %{customdata}<br>Lỗi %{y:.4f}<extra></extra>")
    layout(fig, 235, "", "Lỗi tái tạo", t=34)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.2, x=0, font_size=14))
    if t.length <= 90:
        fig.update_xaxes(tickvals=np.arange(t.length) + 1, ticktext=[escape(c) for c in original], tickangle=0,
                         tickfont=dict(family="Consolas, monospace", size=12))
    plot(fig, "errors")
    st.caption(f"Kích thước đầu ra {t.logits.shape[0]} × {t.logits.shape[1]}: mỗi vị trí có {t.logits.shape[0]} "
               "mức tin cậy, một cho mỗi mã ký tự. Lỗi là −log xác suất của ký tự đúng ở nhiệt độ "
               f"{num(info['temperature'], 1)}. Lỗi cao không xác định vị trí tấn công.")


def scoring(t, info, names):
    heading("Gộp các lỗi lớn nhất thành một điểm, rồi so với ngưỡng", "live")
    explain("Chỉ lấy nhóm lỗi lớn nhất để một đoạn bất thường ngắn không bị pha loãng bởi nhiều ký tự dễ tái tạo.")
    threshold, alert = info["threshold"], t.score >= info["threshold"]
    k = len(t.top)
    parts = [
        ("Chọn lỗi", f"k = {k}", f"⌈{num(info['fraction'], 2)} × {t.length}⌉ lỗi lớn nhất"),
        ("Trung bình lũy thừa", num(t.power_mean, 4), f"Số mũ {num(info['power'], 2)}"),
        ("Hệ số độ dài", num(t.length_factor, 4), f"({t.length} / {info['limit']})<sup>{num(info['length_power'], 2)}</sup>"),
        ("Điểm bất thường", num(t.score, 4), "Tích của hai số bên trái"),
        ("Kết luận", "Bất thường" if alert else "Bình thường", f"{num(t.score)} {'≥' if alert else '&lt;'} T* = {num(threshold)}"),
    ]
    st.html('<div class="chain">' + "".join(
        f'<div class="{("danger" if alert else "safe") if i == 4 else ""}"><span>{a}</span><b>{b}</b><small>{c}</small></div>'
        for i, (a, b, c) in enumerate(parts)) + "</div>")
    left, right = st.columns([2, 3])
    with left:
        st.markdown(f"**{k} lỗi lớn nhất**")
        labels = [f"{visible(t.text[i])}  (vị trí {i + 1})" for i in t.top]
        fig = go.Figure(go.Bar(x=t.errors[t.top], y=np.arange(k), orientation="h", marker_color=MARKED,
                               text=[num(float(e), 3) for e in t.errors[t.top]], textposition="auto", textfont_color="#fff", insidetextfont_color="#1a1204",
                               customdata=labels, hovertemplate="%{customdata}<br>Lỗi %{x:.4f}<extra></extra>"))
        layout(fig, 260, "Lỗi tái tạo")
        fig.update_yaxes(autorange="reversed", showgrid=False, tickvals=np.arange(k), ticktext=[escape(x) for x in labels])
        plot(fig, "top")
    with right:
        distribution(t.score, threshold)
    st.caption("Phân bố nền lấy từ điểm Test đã lưu của lần chia 1. Điểm và kết luận là suy luận trực tiếp.")


info = thong_tin()
vocab = mo_hinh()[1]
names = {i: {"<PAD>": "∅", "<UNK>": "�"}.get(c, c) for c, i in vocab.items()}

title("Minh họa thuật toán", source("live", "giá trị lấy từ mô hình"))
options = ([CURRENT] if state.get("algo_text") else []) + SAMPLES
if state.get("algo_name") not in options:
    state.algo_name = CURRENT if CURRENT in options else "SQL Injection"
if state.get("stage") not in STAGES:
    # Mở thẳng một bước bằng địa chỉ /thuat-toan?buoc=4.
    start = st.query_params.get("buoc", "1")
    state.stage = state.get("stage_kept", STAGES[int(start) - 1 if start in list("12345") else 0])
with st.container(border=True, key="entry"):
    st.pills("Yêu cầu", options, required=True, key="algo_name", label_visibility="collapsed")
    if state.algo_name == CURRENT:
        text, label = state.algo_text, state.algo_label
    else:
        raw, label = demo.MAU[SAMPLES.index(state.algo_name)]
        text = demo.chuan_hoa(raw)
    st.html(f'<div class="compare one"><div><span>Chuỗi sau tiền xử lý'
            f'{" · nhãn thật: " + escape(label) if label else ""}</span><code>{escape(text)}</code></div></div>')
with st.container(horizontal=True, vertical_alignment="center", key="stages"):
    index = STAGES.index(state.stage)
    st.button("Trước", icon=":material/arrow_back:", disabled=index == 0, on_click=move, args=(-1,))
    st.segmented_control("Bước", STAGES, required=True, key="stage", label_visibility="collapsed")
    st.button("Tiếp", icon=":material/arrow_forward:", disabled=index == len(STAGES) - 1, on_click=move, args=(1,))
state.stage_kept = state.stage
(encoding, branches, latent, reconstruction, scoring)[index](vet(text), info, names)
