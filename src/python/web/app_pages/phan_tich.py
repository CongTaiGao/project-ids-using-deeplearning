from html import escape

import streamlit as st

from giao_dien import analyse, count, num, source, title
from python import demo
from tai_nguyen import diem_tho, mau_theo_nhom, nguong, thong_ke

EXAMPLES = [
    "Mẫu thường", "Mẫu thường dài", "SQL Injection", "OS Command Injection",
    "HTTP Response Splitting", "SQLi bị bỏ sót", "Thường có payload", "Tự nhập",
]
MODES = ["Mẫu trình bày và tự nhập", "Tập kiểm thử: TP, TN, FP, FN"]
KINDS = {"TP": "Phát hiện đúng", "TN": "Đúng mẫu thường", "FP": "Báo nhầm", "FN": "Bỏ sót"}
state = st.session_state


def choose_example():
    index = EXAMPLES.index(state.case_name)
    state.request = demo.MAU[index][0] if index < len(demo.MAU) else ""
    state.latest = state.request


def submit():
    state.latest = state.request.strip()
    state.case_name = next((EXAMPLES[i] for i, (x, _) in enumerate(demo.MAU)
                            if x == state.latest), EXAMPLES[-1])


def step_sample(kind, size, move):
    state[f"row_{kind}"] = (state.get(f"row_{kind}", 0) + move) % size


def verdict(label, attack, score, threshold):
    """So nhãn thật với kết luận của mô hình."""
    alert = score >= threshold
    kind = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[int(attack), int(alert)]
    tone = "regular" if kind in ("TP", "TN") else "abnormal"
    st.html(f'<div class="case"><span class="{tone}">{kind} · {KINDS[kind]}</span>'
            f'<span>Nhãn thật SR-BH 2020 <b>{escape(label)}</b></span>'
            f'<span>Mô hình kết luận <b>{"Bất thường" if alert else "Bình thường"}</b></span></div>')


def show(request, label, attack, *, stored=None):
    text = request if stored is not None else demo.chuan_hoa(request)
    state.algo_text, state.algo_label = text, label
    if stored is None:
        st.html('<div class="compare"><div><span>Chuỗi nhập vào</span>'
                f'<code>{escape(request)}</code></div><div><span>Sau tiền xử lý</span>'
                f'<code>{escape(text)}</code></div></div>')
    holder = st.container()
    score, threshold = analyse(request, label, normalized=stored is not None, stored=stored)
    if label:
        with holder:
            verdict(label, attack, score, threshold)
    st.page_link("app_pages/thuat_toan.py", label="Xem từng bước thuật toán với yêu cầu này",
                 icon=":material/account_tree:")


def manual():
    if "latest" not in state:
        state.latest = demo.MAU[0][0]
    if "request" not in state:
        state.request = state.latest
        submit()
    with st.container(border=True, key="entry"):
        st.pills("Mẫu kiểm thử", EXAMPLES, required=True, on_change=choose_example,
                 key="case_name", label_visibility="collapsed")
        with st.form("query", border=False):
            left, right = st.columns([6, 1], gap="small", vertical_alignment="center")
            with left:
                st.text_input("Yêu cầu HTTP", key="request", label_visibility="collapsed",
                              placeholder="Nhập đường dẫn hoặc dòng yêu cầu HTTP",
                              autocomplete="off", icon=":material/terminal:", max_chars=8192)
            with right:
                st.form_submit_button("Phân tích", type="primary", width="stretch",
                                      icon=":material/search:", on_click=submit)
    if not state.latest:
        st.info("Nhập đường dẫn hoặc dòng yêu cầu HTTP để phân tích.")
        return
    label = next((label for text, label in demo.MAU if text == state.latest), None)
    show(state.latest, label, bool(label) and not label.startswith("Normal"))


def test_set():
    raw = diem_tho()
    total = thong_ke(raw["y_test"], raw["s_test"], nguong())
    groups = mau_theo_nhom()
    with st.container(border=True, key="entry"):
        with st.container(horizontal=True, vertical_alignment="center"):
            state.setdefault("kind", state.get("kind_kept", "TP"))
            kind = st.pills("Nhóm kết quả", list(KINDS), required=True, key="kind", label_visibility="collapsed",
                            format_func=lambda k: f"{k} · {KINDS[k]} · {count(total[k])}")
            state.kind_kept = kind
            rows = groups[kind]
            index = state.setdefault(f"row_{kind}", 0)
            st.button("Mẫu trước", icon=":material/chevron_left:", on_click=step_sample, args=(kind, len(rows), -1))
            st.button("Mẫu sau", icon=":material/chevron_right:", on_click=step_sample, args=(kind, len(rows), 1))
        case = rows.iloc[index]
        st.html(f'<div class="compare one"><div><span>Mẫu #{int(case.id)} · {index + 1}/{count(len(rows))} mẫu {kind} '
                f'có trong ứng dụng · chuỗi đã chuẩn hóa</span><code>{escape(case.request)}</code></div></div>')
    show(case.request, case.label, bool(case.y), stored=float(case.score))
    st.caption(f"Số lượng từng nhóm tính trên toàn bộ {count(len(raw['y_test']))} mẫu Test của lần chia 1. "
               "FP và FN được lưu đủ. TP và TN mỗi nhóm lưu 150 mẫu lấy ngẫu nhiên. "
               f"Điểm Test đã lưu của mẫu này là {num(case.score, 6)}, có thể lệch nhẹ so với điểm vừa tính "
               "vì lượt thực nghiệm chạy theo lô trên GPU.")


title("Phát hiện trực tiếp", source("live", "CPU · checkpoint lần chia 1"))
state.setdefault("mode", state.get("mode_kept", MODES[0]))
mode = st.segmented_control("Nguồn yêu cầu", MODES, required=True, key="mode", label_visibility="collapsed")
state.mode_kept = mode
(manual if mode == MODES[0] else test_set)()
