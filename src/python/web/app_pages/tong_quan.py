import streamlit as st

from giao_dien import count, heading, num, source, title
from tai_nguyen import thong_tin

info = thong_tin()
cfg = info["config"]
V, L, D = info["vocab"], info["limit"], info["width"]
B, C = info["branch"], info["latent"]
half, quarter = L // 2, L // 4
kernels = "/".join(map(str, info["kernels"]))


def step(number, name, shape, note):
    return (f'<div class="step"><i>{number}</i><b>{name}</b><code>{shape}</code><span>{note}</span></div>')


def group(name, css, steps):
    return f'<div class="lane {css}"><h3>{name}</h3><div class="steps">{"".join(steps)}</div></div>'


title("Hệ thống phát hiện truy vấn Web bất thường", source("diagram", "kích thước và thông số đọc từ checkpoint"))

st.html('<div class="section"><h2>Suy luận</h2><span class="context">Mỗi yêu cầu đi qua mô hình đã huấn luyện '
        'đúng một lần. Trọng số không thay đổi.</span></div>')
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
