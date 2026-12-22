import streamlit as st

from giao_dien import analyse, title
from python import demo

EXAMPLES = [
    "Mẫu thường", "Mẫu thường dài", "SQL Injection", "OS Command Injection",
    "HTTP Response Splitting", "SQLi bị bỏ sót", "Thường có payload", "Tự nhập",
]
state = st.session_state


def choose_example():
    index = EXAMPLES.index(state.case_name)
    state.request = demo.MAU[index][0] if index < len(demo.MAU) else ""
    state.latest = state.request


def submit():
    state.latest = state.request.strip()
    state.case_name = next((EXAMPLES[i] for i, (x, _) in enumerate(demo.MAU)
                            if x == state.latest), EXAMPLES[-1])


title("Phân tích yêu cầu HTTP", "SR-BH 2020 &nbsp; / &nbsp; Lần chia 1 &nbsp; / &nbsp; CPU")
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
if state.latest:
    label = next((label for text, label in demo.MAU if text == state.latest), None)
    analyse(state.latest, label)
else:
    st.info("Nhập đường dẫn hoặc dòng yêu cầu HTTP để phân tích.")
