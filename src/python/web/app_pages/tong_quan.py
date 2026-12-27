from html import escape

import streamlit as st

from giao_dien import count, distribution, icon, num, source
from python import demo
from tai_nguyen import METRICS, MODEL, SAMPLES, ket_qua_test, phan_tich_nhan, thong_tin, vet

info = thong_tin()
scores, splits = ket_qua_test()
cfg = info["config"]
V, L, D = info["vocab"], info["limit"], info["width"]
B, C = info["branch"], info["latent"]
half, quarter = L // 2, L // 4
kernels = "/".join(map(str, info["kernels"]))


def results():
    with st.container(key="overview-results", horizontal=True, vertical_alignment="center"):
        with st.container(width="content", gap=None):
            st.page_link("app_pages/ket_qua.py", label="Kết quả SR-BH 2020",
                         icon=":material/arrow_forward:", icon_position="right")
            st.html(f'<div class="context">Test · Trung bình {splits} lần chia</div>')
        cells = "".join(
            f'<div class="{"primary" if name == "F1" else ""}">{name}<b>{num(scores[name])}</b></div>'
            for name in METRICS
        )
        st.html(f'<div class="overview-metrics">{cells}</div>')


def example():
    st.html(f'<div class="bar"><strong>{icon("graph")}Chấm điểm yêu cầu</strong>'
            f'{source("live", "CPU")}</div>')
    options = ["Mẫu thường", "SQL Injection", "SQLi bị bỏ sót"]
    sample = st.pills("Chọn yêu cầu HTTP", options, default="SQL Injection",
                      required=True, label_visibility="collapsed", key="overview-sample")
    request, label = demo.MAU[SAMPLES.index(sample)]
    text = demo.chuan_hoa(request)
    score, threshold = vet(text).score, info["threshold"]
    st.html(f'<div class="compare one"><code>{escape(text)}</code></div>')
    distribution(score, threshold, compact=True)
    alert = score >= threshold
    verdict, tone = ("Bất thường", "abnormal") if alert else ("Bình thường", "regular")
    if not alert and not label.startswith("Normal"):
        verdict, tone = "Bỏ sót (FN)", "missed"
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(f'<div class="case"><span class="{tone}">{verdict}</span>'
                f'<b>{num(score / threshold, 2)} × ngưỡng</b></div>', width="content")
        st.page_link("app_pages/thuat_toan.py", label="Xem cách tính điểm",
                     icon=":material/arrow_forward:", icon_position="right",
                     query_params={"mau": sample, "buoc": "5"})


def recall_by_label():
    labels = phan_tich_nhan()["recall_theo_loai"]
    lowest = sorted(labels.items(), key=lambda item: item[1][MODEL]["recall"])[:5]
    overall = 100 * scores["Recall"]
    bars = []
    for label, data in lowest:
        name = escape(label.split(" - ", 1)[-1])
        percent = 100 * data[MODEL]["recall"]
        bars.append(
            f'<div class="recall-row"><span>{name}</span><b>{num(percent, 2)}%</b>'
            f'<div><i style="width:{percent:.3f}%"></i></div></div>'
        )
    st.html(f"""
        <div class="bar"><strong>{icon("ratio")}Tỷ lệ phát hiện theo loại tấn công</strong></div>
        <div class="context">{len(lowest)} nhãn có Recall thấp nhất · Test · Trung bình {splits} lần chia</div>
        <div class="recall-bars" style="--overall:{overall:.3f}%">{"".join(bars)}</div>
    """)
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(f'<div class="recall-key">Recall chung {num(overall, 2)}%</div>', width="content")
        st.page_link("app_pages/gioi_han.py", label="Xem phân tích lỗi",
                     icon=":material/arrow_forward:", icon_position="right", query_params={"muc": "recall"})


def step(number, name, shape, note):
    return (f'<div class="step"><i>{number}</i><b>{name}</b><code>{shape}</code><span>{note}</span></div>')


def group(name, css, steps):
    return f'<div class="lane {css}"><h3>{name}</h3><div class="steps">{"".join(steps)}</div></div>'


with st.container(key="overview-intro", horizontal=True, vertical_alignment="center",
                  horizontal_alignment="distribute"):
    st.html(f"""
        <div class="title-row"><h1>Hệ thống phát hiện truy vấn Web bất thường</h1></div>
        <div class="context">MSLG-CAE học từ các yêu cầu HTTP bình thường và chấm điểm dựa trên
        {info["fraction"]:.0%} ký tự có lỗi tái tạo cao nhất.</div>
    """, width="content")
    st.page_link("app_pages/phan_tich.py", label="Thử phát hiện", icon=":material/radar:")

results()
with st.container(key="overview-panels"):
    left, right = st.columns([1.25, 1])
    with left.container(key="overview-demo", height="stretch"):
        example()
    with right.container(key="overview-recall", height="stretch"):
        recall_by_label()

st.html(f"""
    <div class="section">
      <h2>Suy luận</h2>
      {source("diagram", "kích thước và thông số đọc từ checkpoint")}
    </div>
    <div class="context">Mỗi yêu cầu đi qua mô hình đúng một lần. Trọng số giữ nguyên.</div>
""")
st.html('<div class="flow">' + group("Đầu vào", "data", [
    step(1, "Yêu cầu HTTP", "văn bản", "Phương thức, đường dẫn, phiên bản"),
    step(2, "Tiền xử lý", "văn bản", "NFKC, chữ thường, gộp khoảng trắng"),
    step(3, "Mã hóa ký tự", f"{L}", f"Cắt hoặc đệm đủ {L} ô, từ điển {V} mã"),
]) + group("Mạng MSLG-CAE", "model", [
    step(4, "CNN đa tỉ lệ", f"{3 * B} × {half}", f"Nhúng {D} × {L}, ba nhánh nhân {kernels}"),
    step(5, "Nén và cổng ẩn", f"{C} × {quarter}", f"{C} hệ số cổng, mỗi kênh một hệ số"),
    step(6, "Bộ giải mã", f"{V} × {L}", "Đoán lại ký tự ở từng vị trí"),
]) + group("Chấm điểm", "score", [
    step(7, "Lỗi tái tạo", "1 lỗi / ký tự", "Entropy chéo, bỏ qua phần đệm"),
    step(8, "Điểm bất thường", "1 số", f"Gộp {info['fraction'] * 100:.0f}% lỗi lớn nhất, chỉnh theo độ dài"),
    step(9, "So với ngưỡng T*", num(info["threshold"]), "Điểm ≥ T*: bất thường. Điểm &lt; T*: bình thường"),
]) + "</div>")

st.html('<div class="section"><h2>Huấn luyện</h2><span class="context">Đã hoàn tất trước, không chạy trong ứng dụng '
        'này. Chỉ dùng yêu cầu bình thường.</span></div>')
noise = f"{cfg['denoising'] * 100:.0f}%"
st.html(f'''
<div class="train">
  <div class="box"><b>Chuỗi sạch x</b><span>{count(info["train"])} mẫu thường</span></div>
  <div class="pair">
    <div class="box"><b>Bản nhiễu 1</b><span>{noise} ký tự thành UNK</span></div>
    <div class="box"><b>Bản nhiễu 2</b><span>{noise} ký tự thành UNK</span></div>
  </div>
  <div class="box shared"><b>Bộ mã hóa và cổng</b><span>Dùng chung tham số cho hai bản nhiễu</span></div>
  <div class="pair">
    <div class="box"><b>Z̃⁽¹⁾ → giải mã</b><span>Tái tạo chuỗi sạch</span></div>
    <div class="box"><b>Z̃⁽²⁾</b><span>Chỉ để đối chiếu với Z̃⁽¹⁾</span></div>
  </div>
  <div class="losses">
    <div><b>L<sub>rec</sub></b><span>Tái tạo đúng x từ bản nhiễu 1</span></div>
    <div><b>{num(cfg["lambda_con"], 1)} · L<sub>con</sub></b><span>Z̃⁽¹⁾ và Z̃⁽²⁾ gần nhau</span></div>
    <div><b>10⁻⁵ · L<sub>sparse</sub></b><span>Độ mở trung bình của cổng</span></div>
  </div>
  <div class="box done"><b>Checkpoint</b><span>Vòng {info["epoch"]} · {count(info["params"])} tham số</span></div>
</div>''')

st.caption(f"Checkpoint lần chia 1, seed {info['seed']}. T* chọn trên tập xác thực: F1 lớn nhất với FPR ≤ 10%. "
           f"Từ điển có 55–58 mã tùy lần chia, checkpoint này dùng {V}.")
