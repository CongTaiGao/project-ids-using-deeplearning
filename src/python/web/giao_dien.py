"""Thành phần trình bày chung cho các trang."""

from base64 import b64encode
from html import escape

import numpy as np
import streamlit as st

from tai_nguyen import diem_tho, mo_hinh

# Nhãn thật: xanh dương là mẫu thường, đỏ hồng là mẫu tấn công. Vàng nâu dành cho mẫu thường có payload.
NORMAL, ATTACK, MARKED = "#3f8ff0", "#e0596f", "#c98a2b"
SOURCES = {
    "live": "Suy luận trực tiếp",
    "saved": "Dữ liệu thực nghiệm lưu sẵn",
    "diagram": "Sơ đồ minh họa",
}

PATHS = {
    "score": "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M12 12l5-5M7 15l-1 1m12 0-1-1M12 5v1M6 9l1 1",
    "threshold": "M4 4v16M20 4v16M12 3v3m0 4v4m0 4v3M2 12h6m-2-2 2 2-2 2m16-2h-6m2-2-2 2 2 2",
    "ratio": "M4 18 18 4M5 4a2 2 0 1 0 0 4 2 2 0 1 0 0-4M17 14a2 2 0 1 0 0 4 2 2 0 1 0 0-4",
    "ok": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M8 12l3 3 5-6",
    "alert": "M12 3 2 20h20L12 3ZM12 9v4m0 3v.2",
    "graph": "M3 19h18M3 15c4 0 4-10 7-10s3 10 6 10l5-5",
    "text": "M8 5H3v14h5M16 5h5v14h-5M8 9h8m-8 5h5",
    "grid": "M3 4h18v16H3zM3 9h18M10 4v16",
}


def svg_image(markup, css="symbol", alt=""):
    data = b64encode(markup.encode()).decode("ascii")
    return f'<img alt="{alt}" class="{css}" src="data:image/svg+xml;base64,{data}">'


def icon(name):
    color = {"ok": "#56e2bb", "alert": "#ff8795"}.get(name, "#75aeff")
    return svg_image(f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
            f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" fill="none"><path d="{PATHS[name]}"/></svg>')


def num(x, places=4):
    return f"{x:.{places}f}".replace(".", ",")


def count(x):
    return f"{x:,}".replace(",", ".")


def source(kind, note=""):
    """Nhãn cho biết nội dung đến từ suy luận trực tiếp, kết quả đã lưu hay chỉ là sơ đồ."""
    return f'<span class="source {kind}">{SOURCES[kind]}{" · " + note if note else ""}</span>'


def title(name, context):
    st.html(f'<div class="title-row"><h1>{name}</h1><div class="context">{context}</div></div>')


def heading(name, kind, note=""):
    st.html(f'<div class="section"><h2>{name}</h2>{source(kind, note)}</div>')


def visible(char):
    return "␣" if char == " " else char


def layout(fig, height, xlabel="", ylabel="", **margin):
    """Kiểu chung cho biểu đồ Plotly trên nền tối."""
    axes = dict(automargin=True, gridcolor="#22314a", zeroline=False, title_font_size=14, tickfont_size=13)
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10) | margin, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c3d1e6", size=14), separators=",.",
        hoverlabel=dict(font_size=14), bargap=.25,
    )
    fig.update_xaxes(title_text=xlabel, **axes)
    fig.update_yaxes(title_text=ylabel, title_standoff=10, **axes)
    return fig


def plot(fig, key):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=key)


def card(title, value, symbol, tone=""):
    return (f'<div class="stat {tone}"><div class="stat-label">{title}{icon(symbol)}</div>'
            f'<div class="stat-value">{value}</div></div>')


def overview(score, threshold):
    alert = score >= threshold
    tiles = [
        card("Điểm bất thường", num(score, 6), "score", "focus"),
        card("Ngưỡng T*", num(threshold, 6), "threshold"),
        card("So với ngưỡng", num(score / threshold, 2) + " ×", "ratio"),
        card("Kết luận", "Bất thường" if alert else "Bình thường",
             "alert" if alert else "ok", "danger" if alert else "safe"),
    ]
    st.html('<div class="stats">' + "".join(tiles) + "</div>")


def distribution(score, threshold, split=1, marker="Điểm", *, compact=False):
    """Tần suất theo nhóm trên các khoảng đều nhau của log10(điểm)."""
    raw = diem_tho(split)
    s, y = raw["s_test"], raw["y_test"]
    lo = min(-2.1, np.log10(min(s)) - .06, np.log10(max(score, 1e-12)) - .08)
    hi = max(1., np.log10(max(s)) + .06, np.log10(max(score, 1e-12)) + .08)
    edges = np.linspace(lo, hi, 126)
    curves = []
    for group in (0, 1):
        hist, _ = np.histogram(np.log10(s[y == group]), bins=edges)
        curves.append(hist / hist.sum() * 100)
    ymax = np.ceil(np.max(curves) / 2) * 2

    def pos(x):
        return (np.log10(max(x, 1e-12)) - lo) / (hi - lo) * 100

    svg = []
    for level in (0, .5, 1):
        top = 110 - level * 100
        svg.append(f'<path d="M0 {top}H1100" stroke="#29384f" stroke-dasharray="4 5"/>')
    for hist, color, gid in zip(curves, (NORMAL, ATTACK), ("normal", "attack")):
        steps = " ".join(f"V{110 - v / ymax * 100:.2f}H{(i+1) * 1100 / len(hist):.2f}"
                         for i, v in enumerate(hist))
        path = "M0 110" + steps + "V110"
        svg.append(f'<defs><linearGradient id="{gid}" x2="0" y2="1">'
                   f'<stop offset="0%" stop-color="{color}" stop-opacity=".65"/>'
                   f'<stop offset="100%" stop-color="{color}" stop-opacity=".09"/>'
                   f'</linearGradient></defs><path d="{path}" fill="url(#{gid})" '
                   f'stroke="{color}" stroke-width="1.5" vector-effect="non-scaling-stroke"/>')
    ticks = [10.0 ** i * f for i in range(int(np.floor(lo)), int(np.ceil(hi))+1)
             for f in (1, 2, 5)]
    labels = "".join(f'<span style="left:{pos(v)}%">{str(f"{v:g}").replace(".", ",")}</span>'
                     for v in ticks if 0 <= pos(v) <= 100.001)
    marks = [(threshold, "limit", f"T* {num(threshold)}")]
    if not np.isclose(score, threshold, rtol=1e-7, atol=1e-10):
        marks.append((score, "current", f"{marker} {num(score)}"))
    else:
        marks[0] = (threshold, "limit", f"{marker} = T*")
    needles = ""
    for value, kind, label in marks:
        x = min(100, max(0, pos(value)))
        align = "start" if x < 12 else "end" if x > 88 else ""
        if kind == "current" and abs(pos(threshold) - x) < 16:
            align += " lower"
        needles += f'<div class="needle {kind} {align}" style="left:{x}%"><b>{label}</b></div>'
    chart = svg_image(
        '<svg xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none" '
        'viewBox="0 0 1100 110">' + "".join(svg) + "</svg>",
        "histogram", "Tỷ lệ mẫu theo nhóm trên thang điểm logarit",
    )
    title = (f'<span class="context">Test · Lần chia {split} · Thang log</span>' if compact
             else f"<strong>{icon('graph')}Vị trí của điểm so với ngưỡng</strong>")
    footer = "" if compact else f"""
      <div class="foot"><span>Test · Lần chia {split} · {count(len(s))} mẫu</span>
      <span>Thang logarit. Điểm là mức lỗi tái tạo, không phải xác suất tấn công.</span></div>"""
    st.html(f"""
    <section class="{'compact' if compact else 'panel'} distribution">
      <div class="bar">{title}
        <div class="legend"><span class="normal">Mẫu thường</span>
        <span class="attack">Mẫu tấn công</span></div>
      </div>
      <div class="plot">
        <div class="axis"><span>{ymax:g}%</span><span>{ymax/2:g}%</span><span>0%</span></div>
        {chart}
        {needles}<div class="ticks">{labels}</div>
      </div>
      {footer}
    </section>""")


def heatmap(text, errors, source_label=None):
    letters = []
    for i, (char, loss) in enumerate(zip(text, errors), 1):
        level = "hot" if loss >= 2 else "warm" if loss >= .5 else "cool"
        letters.append(f'<span class="{level}" title="Vị trí {i} · CE {num(loss)}">'
                       f'{escape(char)}</span>')
    ref = (f'<span>Nhãn gốc SR-BH 2020 · <b>{escape(source_label)}</b></span>'
           if source_label else '<span>Yêu cầu tự nhập</span>')
    st.html(f"""
    <section class="panel heat">
      <div class="bar"><strong>{icon('text')}Lỗi tái tạo theo ký tự</strong>
        <div class="legend"><span class="low">CE &lt; 0,5</span>
        <span class="mid">0,5 ≤ CE &lt; 2</span><span class="high">CE ≥ 2</span></div>
      </div>
      <div class="letters">{''.join(letters)}</div>
      <div class="foot">{ref}<span>Lỗi cao chỉ cho biết ký tự khó tái tạo, không xác định vị trí tấn công.</span></div>
    </section>""")


def analyse(request, label=None, *, saved_score=None, normalized=False, stored=None):
    """Chấm một yêu cầu và trình bày kết quả. Trả về (điểm, ngưỡng).

    saved_score: điểm Test đã lưu, chỉ vẽ lỗi theo ký tự (trang Phân tích lỗi).
    stored: điểm Test đã lưu dùng để đối chiếu, vẫn trình bày đầy đủ kết quả suy luận.
    """
    from python import demo

    model, vocab, length, threshold = mo_hinh()
    text = request if normalized or saved_score is not None else demo.chuan_hoa(request)
    score, errors = demo.cham(model, vocab, length, text)
    if saved_score is None:
        overview(score, threshold)
        distribution(score, threshold)
    saved = stored if saved_score is None else saved_score
    if saved is not None:
        # Các phép tính theo lô trên GPU và từng mẫu trên CPU có thể lệch ở chữ số cuối.
        if (saved >= threshold) != (score >= threshold) or not np.isclose(
                saved, score, rtol=.001 if stored is None else .005, atol=1e-5):
            st.warning(f"Điểm CPU {num(score, 6)} khác điểm Test đã lưu {num(saved, 6)}. "
                       + ("Bảng dùng điểm Test gốc." if saved_score is not None else ""))
    heatmap(text, errors, label)
    if len(text) > length:
        st.caption(f"Chỉ {length} ký tự đầu trong {count(len(text))} ký tự được chấm điểm.")
    with st.expander("Chi tiết tiền xử lý"):
        unknown = sorted({repr(c) for c in text[:length] if c not in vocab})
        st.caption("Chuỗi sau chuẩn hóa")
        st.code(text, language=None, wrap_lines=True)
        st.text(f"Độ dài {len(text)}  ·  Đã đọc {len(errors)}/{length}  ·  "
                f"Đệm <PAD> {length-len(errors)}  ·  Cắt {len(text)-len(errors)}")
        st.text("Ký tự chuyển thành <UNK>  " + (", ".join(unknown) or "Không có"))
    return score, threshold
