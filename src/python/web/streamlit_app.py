"""Chạy từ thư mục gốc bằng python -m streamlit run src/python/web/streamlit_app.py."""

import streamlit as st

from tai_nguyen import WEB
from giao_dien import svg_image

st.set_page_config(page_title="MSLG-CAE · Phát hiện truy vấn Web bất thường", layout="wide",
                   initial_sidebar_state="collapsed")
pages = [
    st.Page("app_pages/tong_quan.py", title="Tổng quan", icon=":material/account_tree:", default=True),
    st.Page("app_pages/phan_tich.py", title="Phát hiện", icon=":material/radar:", url_path="phat-hien"),
    st.Page("app_pages/thuat_toan.py", title="Thuật toán", icon=":material/schema:", url_path="thuat-toan"),
    st.Page("app_pages/ket_qua.py", title="Kết quả", icon=":material/monitoring:", url_path="ket-qua"),
    st.Page("app_pages/gioi_han.py", title="Phân tích lỗi", icon=":material/manage_search:",
            url_path="phan-tich-loi"),
]
current = st.navigation(pages, position="hidden")
st.html(WEB / "style.css")
with st.container(key="menu", horizontal=True, vertical_alignment="center"):
    logo = svg_image('''<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36"
          fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path fill="#1a3770" stroke="#478dff" d="M18 2 32 9v10Q31 28 18 34 5 28 4 19V9Z"/>
          <path stroke="#99d8ff" stroke-width="2.2" d="M8 18h5l3-7 4 13 3-6h5"/>
        </svg>''', "logo")
    st.html(f'<div class="wordmark">{logo}MSLG-CAE</div>', width="content")
    for page in pages:
        st.page_link(page)
    st.html('<div class="local"><i></i>Chạy cục bộ</div>', width="content")
try:
    current.run()
except FileNotFoundError as exc:
    st.error(f"Thiếu tệp {exc.filename}. Hãy kiểm tra thư mục models/default và dữ liệu của ứng dụng.")
    st.code("python src/python/web/chuan_bi.py\npython src/python/web/chuan_bi_minh_hoa.py")
