"""Streamlit UI for Kids Country Street-View Quiz (Google Gemini + Street View + Satellite + YouTube)."""

import uuid
from html import escape
from pathlib import Path

import streamlit as st
# import streamlit.components.v1 as components  # [Google Maps JS API 주석 처리]
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from graph import graph
from nodes import _extract_text
# from nodes import _get_google_cloud_api_key  # [Google Maps API 주석 처리]
from state import CATEGORIES

# Each landmass is clipped within a repeating map panel.
LAND_SHAPES = (
    '<i style="clip-path:polygon(3.33% 13.33%,6.11% 10.56%,11.11% 11.67%,15.83% 11.11%,21.39% 7.78%,26.67% 10.00%,27.50% 15.00%,23.89% 17.78%,25.83% 20.00%,28.33% 18.33%,29.72% 15.00%,33.61% 19.44%,32.22% 23.89%,30.28% 25.56%,28.61% 30.56%,27.50% 32.78%,27.50% 36.11%,26.67% 33.33%,25.00% 33.33%,23.06% 35.56%,22.78% 39.44%,24.72% 40.00%,25.83% 37.78%,25.83% 41.11%,27.22% 44.44%,28.33% 45.56%,27.22% 45.56%,25.00% 41.67%,22.78% 40.56%,20.83% 38.33%,19.17% 32.78%,18.06% 32.22%,17.22% 31.11%,15.56% 27.78%,15.28% 23.33%,13.61% 20.00%,11.11% 16.67%,8.06% 16.11%,5.56% 18.89%,4.17% 16.11%)"></i>'
    '<i style="clip-path:polygon(27.50% 43.33%,30.00% 43.89%,32.78% 43.89%,35.00% 47.22%,36.11% 49.44%,40.00% 52.78%,40.28% 55.56%,38.89% 60.56%,38.61% 62.78%,36.67% 65.56%,35.56% 68.33%,33.89% 71.11%,31.94% 73.89%,31.67% 78.33%,30.56% 80.56%,29.17% 77.78%,29.72% 71.11%,30.28% 67.22%,30.28% 60.56%,28.61% 56.67%,27.50% 52.78%)"></i>'
    '<i style="clip-path:polygon(35.28% 16.67%,32.78% 12.78%,31.39% 7.22%,33.89% 4.44%,42.50% 3.89%,45.00% 7.22%,43.61% 11.11%,38.33% 16.67%)"></i>'
    '<i style="clip-path:polygon(45.28% 41.67%,45.56% 37.78%,47.22% 33.33%,48.61% 30.00%,52.50% 29.44%,53.61% 31.67%,56.39% 32.22%,58.89% 32.78%,59.72% 35.00%,61.11% 41.11%,62.22% 43.33%,64.17% 43.33%,63.61% 48.33%,61.39% 54.44%,61.11% 58.89%,59.72% 61.11%,59.17% 65.56%,57.78% 68.33%,55.56% 69.44%,54.44% 65.56%,53.33% 58.89%,53.61% 54.44%,52.50% 50.56%,51.39% 47.22%,49.17% 47.22%,46.94% 45.56%)"></i>'
    '<i style="clip-path:polygon(47.22% 30.00%,47.50% 26.11%,49.44% 25.56%,48.61% 23.33%,50.56% 21.67%,52.22% 20.00%,52.78% 17.78%,51.39% 17.22%,53.33% 13.89%,56.39% 10.56%,58.89% 11.67%,57.50% 16.11%,58.33% 17.22%,61.11% 13.33%,66.67% 11.67%,69.44% 9.44%,72.78% 10.00%,77.78% 6.67%,80.83% 8.89%,87.50% 10.00%,90.56% 11.67%,95.28% 11.11%,99.44% 13.89%,96.67% 16.67%,93.89% 20.00%,93.06% 22.22%,92.50% 17.78%,89.44% 20.00%,88.89% 23.33%,86.94% 25.56%,86.11% 26.67%,85.83% 30.56%,85.00% 31.11%,85.00% 27.78%,83.89% 27.78%,83.61% 31.11%,83.89% 33.33%,82.50% 36.67%,80.28% 38.33%,79.72% 41.11%,80.28% 43.33%,79.44% 45.00%,78.06% 42.78%,78.33% 47.22%,77.50% 45.00%,76.94% 40.56%,75.56% 38.33%,74.44% 37.78%,72.50% 41.67%,71.67% 45.56%,70.83% 43.33%,70.00% 38.89%,68.61% 36.67%,66.11% 36.11%,65.28% 35.00%,64.44% 36.67%,66.11% 37.78%,65.28% 40.56%,62.50% 43.33%,61.39% 40.56%,59.72% 33.89%,58.89% 32.78%,59.72% 30.00%,57.78% 29.44%,57.22% 27.78%,56.39% 30.00%,55.56% 28.33%,53.89% 25.00%,55.00% 27.78%,54.44% 28.89%,53.33% 26.67%,52.22% 25.56%,51.11% 26.11%,50.00% 27.78%,49.72% 29.44%)"></i>'
    '<i style="clip-path:polygon(81.39% 62.22%,82.22% 61.11%,83.89% 60.00%,84.72% 57.78%,86.39% 56.67%,87.78% 56.67%,88.33% 59.44%,89.44% 55.56%,90.56% 60.00%,92.50% 64.44%,91.94% 68.89%,90.56% 71.67%,88.61% 69.44%,86.67% 67.78%,84.44% 68.89%,82.22% 69.44%)"></i>'
    '<i style="clip-path:polygon(63.33% 57.22%,63.89% 59.44%,62.78% 64.44%,62.22% 63.33%)"></i>'
    '<i style="clip-path:polygon(86.11% 32.22%,87.22% 31.11%,88.61% 30.00%,89.44% 27.22%,88.89% 30.00%,87.50% 31.67%)"></i>'
    '<i style="clip-path:polygon(47.50% 22.22%,48.61% 17.78%,49.44% 17.22%,50.28% 21.11%)"></i>'
    '<i style="clip-path:polygon(76.39% 46.67%,79.44% 52.78%,78.89% 53.33%,76.67% 49.44%)"></i>'
    '<i style="clip-path:polygon(80.28% 48.89%,82.50% 46.11%,83.06% 50.00%,81.94% 52.22%,80.56% 51.67%)"></i>'
    '<i style="clip-path:polygon(83.33% 39.44%,84.17% 40.56%,84.72% 45.56%,83.61% 43.33%)"></i>'
    '<i style="clip-path:polygon(86.67% 51.11%,89.17% 51.67%,91.67% 53.89%,90.28% 55.00%,87.78% 52.78%)"></i>'
    '<i style="clip-path:polygon(96.11% 75.56%,97.78% 72.22%,99.17% 70.56%,98.61% 73.33%,96.94% 76.11%)"></i>'
)

CATEGORY_ICONS: dict[str, str] = {
    "건물": "🏛️",
    "교통시설": "🚄",
    "자연": "🌿",
}

NODE_LABELS: dict[str, str] = {
    "onboarding": "🪪 탐험가 등록 완료",
    "load_stage": "📚 문제 은행에서 단계별 3문항 로드 완료",
    "prepare_question": "🌍 mock_data 거리뷰 & 위성사진 로드 완료",
    "quiz_hitl": "🕵️ 대화 의도 분석 / 정답 판별 완료",
    "hint0_rag": "📚 구글링 RAG 역사·최근 이슈 힌트 생성 완료",
    "rag_tools": "🔎 구글링 RAG 도구(ToolNode) 검색 완료",
    "hint1_satellite": "🛰️ 위성사진 힌트 준비 완료",
    "hint2_image": "📝 기후·이미지 세부 단서 힌트 정제 완료",
    "guardrail": "🛡️ 어린이 안전성·스포일러 가드레일 검수 완료",
    "wrong_youtube": "📺 [병렬] YouTube 학습 영상 검색 완료",
    "wrong_study_card": "🃏 [병렬] 핵심 지리 복습 카드 생성 완료",
    "video_lesson": "🎬 오답 학습 영상 & 복습 카드 준비 완료",
    "advance_question": "➡️ 다음 단계/재도전 여부 확인 완료",
    "complete": "🏆 탐험 완료 처리",
}

st.set_page_config(
    page_title="세계 나라 로드뷰 퀴즈 탐험",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _get_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def _extract_interrupt(result: dict) -> dict | None:
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _extract_pending_from_state() -> dict | None:
    snap = graph.get_state(_get_config())
    for task in snap.tasks or ():
        if getattr(task, "interrupts", None):
            return getattr(task.interrupts[0], "value", task.interrupts[0])
    return None


def _run_graph(payload) -> None:
    try:
        st.session_state.last_error = None
        result = graph.invoke(payload, _get_config())
        st.session_state.pending_interrupt = _extract_interrupt(result)
    except Exception as e:
        st.session_state.last_error = f"{type(e).__name__}: {e}"


def _run_graph_with_status(payload, title: str) -> None:
    try:
        st.session_state.last_error = None
        pending = None
        with st.status(title, expanded=True) as status:
            st.write("🚀 탐험 에이전트를 실행하고 있어요...")
            for chunk in graph.stream(payload, _get_config(), stream_mode="updates"):
                if "__interrupt__" in chunk:
                    pending = _extract_interrupt(chunk)
                    continue
                for node_name, node_out in chunk.items():
                    label = NODE_LABELS.get(node_name, f"⚙️ {node_name} 완료")
                    status.update(label=label, state="running")
                    detail = ""
                    if isinstance(node_out, dict):
                        logs = node_out.get("execution_logs") or []
                        if logs:
                            detail = f" — `{logs[-1]}`"
                    st.write(f"• {label}{detail}")
            status.update(label="✅ 준비 완료!", state="complete", expanded=False)

        if pending is None:
            pending = _extract_pending_from_state()
        st.session_state.pending_interrupt = pending
    except Exception as e:
        st.session_state.last_error = f"{type(e).__name__}: {e}"


def init_session(force_reset: bool = False) -> None:
    if force_reset or "thread_id" not in st.session_state:
        st.session_state.thread_id = f"quiz-{uuid.uuid4().hex[:8]}"
        st.session_state.pending_interrupt = None
        st.session_state.selected_age = 9
        st.session_state.selected_category = CATEGORIES[0]
        st.session_state.balloons_shown_for = None
        st.session_state.last_error = None
        _run_graph({})


init_session()

snapshot = graph.get_state(_get_config())
state = snapshot.values or {}
pending = st.session_state.pending_interrupt

with st.sidebar:
    st.header("🧭 탐험 상태")
    if state.get("nickname"):
        st.write(f"**탐험가:** {state['nickname']} ({state.get('age')}세)")
        st.write(f"**현재 테마:** {CATEGORY_ICONS.get(state.get('category', ''), '')} {state.get('category', '-')}")
        done = state.get("completed_categories") or []
        st.write(f"**완료한 테마 ({len(done)}/{len(CATEGORIES)}):**", ", ".join(done) if done else "없음")
    if st.button("🔄 처음부터 다시 시작", use_container_width=True):
        init_session(force_reset=True)
        st.rerun()

    with st.expander("📜 실행 로그", expanded=False):
        for entry in reversed((state.get("execution_logs") or [])[-20:]):
            st.text(entry)

st.markdown("""
<style>
.stApp {background:#f8f7ef;color:#1d363e}
header[data-testid="stHeader"] {background:transparent}
[data-testid="stMainBlockContainer"] {max-width:1320px;padding-top:3.2rem}
[data-testid="stSidebar"] {background:#eaf0e6}
h1,h2,h3 {color:#193b40;letter-spacing:-.045em}
.stButton button {border-radius:.75rem;min-height:2.8rem}
.stButton button[kind="primary"] {background:#146956;border-color:#146956;color:white}
.stButton button:focus-visible {outline:3px solid #c18b38}
[data-testid="stImage"] img {border-radius:12px}
[data-testid="stChatMessage"] {background:#edf3e9;border-radius:14px}
[data-testid="stMetric"] {background:#fffef8;padding:.8rem 1rem;border:1px solid #d3ddce;border-radius:12px}
.geo-brand {display:flex;align-items:center;gap:.7rem;padding-bottom:1rem;margin-bottom:.6rem;border-bottom:1px solid #c5cebd;color:#144f44;font:bold 1.8rem Georgia,serif}
.geo-brand small {font:600 .92rem sans-serif;color:#4d6860;border-left:1px solid #b8c6bb;padding-left:.8rem}
.st-key-gq_cover {position:relative}
.st-key-gq_form {width:54%;max-width:640px;z-index:1}
.st-key-gq_globe {position:absolute;right:0;top:8%;width:42%;pointer-events:none}
.globe-scene {width:100%;max-width:460px;aspect-ratio:1;position:relative;margin:auto;background:radial-gradient(ellipse,#d5e8d8 5%,transparent 67%)}
.globe-base {position:absolute;left:33%;top:86%;width:34%;height:5%;background:#617d6b;border-radius:50%;box-shadow:0 4px #37584d,0 11px 12px #54725b44}
.globe-post {position:absolute;top:68%;left:48%;width:4%;height:20%;background:linear-gradient(90deg,#34584f,#799780)}
.globe-axis {position:absolute;inset:9% 13% 17%;border-radius:50%;border:.55rem solid transparent;border-left-color:#997951;border-bottom-color:#997951;transform:rotate(25deg)}
.globe-sphere {position:absolute;inset:13% 17% 21%;border-radius:50%;overflow:hidden;isolation:isolate;transform:rotate(14deg);background-color:#a4dfe4}
.gq-map-scroll {position:absolute;inset:0 auto 0 0;width:400%;display:flex;animation:earth-scroll 30s linear infinite}
.gq-map-panel {position:relative;flex:0 0 50%;height:100%;background-color:#a4dfe4}
.gq-map-panel i {position:absolute;inset:0;background-color:#499577}
.gq-map-panel::after {content:"";position:absolute;inset:0;background-image:linear-gradient(to right,#426f7238 1px,transparent 1px),linear-gradient(to bottom,#426f7238 1px,transparent 1px);background-size:8.333% 16.667%}
.globe-sphere::after {content:"";position:absolute;inset:0;border-radius:50%;box-shadow:inset -10px -7px 19px #28575d44,inset 7px 5px 16px #ffffff70}
@keyframes earth-scroll {from{transform:translateX(-50%)}to{transform:translateX(0)}}
@media(prefers-reduced-motion:reduce){.gq-map-scroll{animation:none;transform:translateX(-50%)}}
@keyframes turn-earth {from{background-position:100% 50%}to{background-position:-100% 50%}}
@keyframes depart-globe {to{transform:scale(1.12);opacity:.1}}
.st-key-gq_cover:has(.st-key-gq_depart) .globe-scene {animation:depart-globe .6s ease forwards}
.st-key-gq_form [data-testid="stHorizontalBlock"] {flex-wrap:nowrap;gap:.35rem}
.st-key-gq_form [data-testid="stColumn"] {min-width:0!important}
.st-key-gq_form button {padding:.25rem}
@media(max-width:760px){
 [data-testid="stMainBlockContainer"] {padding:2.7rem 1rem 1rem}
 .st-key-gq_form {width:100%}.st-key-gq_form h2 {max-width:calc(100% - 88px);font-size:1.8rem}
 .st-key-gq_globe {width:84px;top:0}.globe-axis {border-width:2px}
 .st-key-gq_form [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
 .st-key-gq_ages [data-testid="stColumn"] {flex:1 0 16%!important;width:auto!important}
 .st-key-gq_cards [data-testid="stColumn"] {flex:1 1 28%!important;width:auto!important}
}
@media(prefers-reduced-motion:reduce){.globe-sphere,.st-key-gq_cover .globe-scene {animation:none!important}}
/* 탐험 수첩의 종이, 잉크, 선택 색상을 한 쌍으로 지정한다. */
.stApp {--ink:#183349;--pine:#00594d;--paper:#fffaf0;color-scheme:light;background-color:var(--paper);background-image:radial-gradient(#e6debe 0.7px,transparent .8px);background-size:17px 17px;font-family:ui-rounded,"Apple SD Gothic Neo","Malgun Gothic",sans-serif}
.geo-brand {font:900 2rem/1.25 ui-rounded,"Arial Rounded MT Bold",sans-serif;color:#184859;letter-spacing:-.055em;border-color:#d8d8b8}
.geo-brand::before {content:"✦";display:grid;place-items:center;width:1.25em;height:1.25em;background:#ffd36b;border:2px solid #514224;border-radius:11px;transform:rotate(-7deg);font-size:.92em}
.st-key-gq_form h2 {color:#173f4d;font-weight:900;line-height:1.18;text-wrap:balance}
.stApp .stButton button {background:#fffdf5!important;border:2px solid #718582!important;color:#183349!important;min-height:46px;border-radius:14px;box-shadow:0 3px 0 #c6ccba}
.stApp .stButton button [data-testid="stMarkdownContainer"],.stApp .stButton button p,.stApp .stButton button span {color:inherit!important;font-weight:750}
.stApp .stButton button[kind="primary"] {background:#00594d!important;color:#fff!important;border-color:#00483e!important;box-shadow:0 3px 0 #00483e}
.stApp .stButton button:hover {outline:2px solid #38726a;outline-offset:1px}
.stApp .stButton button:focus-visible {outline:3px solid #7141a5!important;outline-offset:3px}
.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stWidgetLabel"] p {color:#183349!important;font-weight:750}
.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-testid="stChatInput"],.stApp [data-testid="stChatInput"] textarea {background:#fffdf5!important;color:#183349!important}
.stApp [data-baseweb="input"] {border:2px solid #718582;border-radius:13px}
.stApp input,.stApp textarea {color:#183349!important;-webkit-text-fill-color:#183349;background:#fffdf5!important;caret-color:#00594d}
.stApp input::placeholder,.stApp textarea::placeholder {color:#586978!important;-webkit-text-fill-color:#586978;opacity:1}
.stApp [data-testid="stChatInputSubmitButton"] {background:#00594d!important;color:white!important}
.stApp [data-testid="stChatMessage"] p,.stApp [data-testid="stMetric"] *,.st-key-gq_form [data-testid="stMarkdownContainer"] {color:#183349}
/* Place each native choice at the center of its photo. */
.st-key-gq_cards [data-testid="stColumn"] {position:relative}
.st-key-gq_cards [data-testid="stVerticalBlock"] {gap:0}
.st-key-gq_cards [data-testid="stColumn"]:has(img) [data-testid="stElementContainer"]:has([data-testid="stButton"]) {position:absolute;inset:0;display:grid;align-items:center;z-index:1}
.st-key-gq_cards [data-testid="stButton"] {display:grid;place-items:center;position:static}
.st-key-gq_cards [data-testid="stButton"] button {width:fit-content;max-width:100%;padding:.35rem .65rem;min-height:40px;position:static;display:grid;place-items:center;text-align:center}
.st-key-gq_cards [data-testid="stButton"] button p {margin:0;line-height:1.2;white-space:nowrap}
.st-key-gq_cards [data-testid="stColumn"]:has(img) button::after {content:"";position:absolute;inset:0;cursor:pointer}
.st-key-gq_cards [data-testid="stColumn"]:has(button[kind="primary"]) img {outline:3px solid #b77d12;outline-offset:-3px}
.st-key-gq_cards button[kind="primary"] {outline:3px solid #eebc4f;outline-offset:2px}
.stApp .st-key-gq_start .stButton button[kind="primary"] {background:#ffd05d!important;color:#332908!important;border-color:#7e5c19!important;box-shadow:0 4px 0 #a47a24;font-size:1.12rem}
.st-key-gq_start button p {font-size:1.1rem}
.gq-friend {position:absolute;inset:0;pointer-events:none}
.gq-face {position:absolute;left:37%;top:41%;width:23%;height:12%;display:flex;justify-content:space-between;align-items:flex-start}
.gq-face i {width:15%;aspect-ratio:.8;border-radius:50%;background:#173846;box-shadow:inset 2px 2px 0 #385762}
.gq-face b {width:31%;height:42%;margin-top:12%;border-bottom:4px solid #173846;border-radius:0 0 60% 60%}
.gq-cheeks {position:absolute;top:49%;left:33%;width:7%;height:3%;border-radius:100%;background:#f3a18a;box-shadow:clamp(22px,8.6vw,115px) 0 #f3a18a}
.gq-plane {position:absolute;top:8%;right:8%;display:grid;place-items:center;background:#fff1bc;border:2px dashed #b18b42;border-radius:50%;width:14%;aspect-ratio:1;transform:rotate(12deg);font-size:clamp(18px,2.8vw,43px)}
.gq-guide {display:block;margin:.1rem auto 0;width:fit-content;max-width:90%;background:#fff8da;color:#38402a;border:1.5px solid #d9bd70;border-radius:16px;padding:.5rem .95rem;font-weight:700;text-align:center}
@media(max-width:760px){.gq-guide{display:none}.gq-plane{border-width:1px;font-size:10px}.gq-face b{border-width:1px}.gq-cheeks{box-shadow:23px 0 #f3a18a}.st-key-gq_ages button p{white-space:nowrap}.st-key-gq_cards button p{font-size:.88rem}}

/* Decorate the cover around the form and globe, keeping controls readable. */
.stApp:has(.st-key-gq_cover) {
    background-image:
        radial-gradient(ellipse at 50% 26%, #fffdf6 8%, transparent 65%),
        linear-gradient(180deg, #d7f1fa 0%, #eff9f9 54%, #fff6df 100%);
    background-attachment: fixed;
}
.globe-scene {
    isolation: isolate;
    background: radial-gradient(ellipse at 50% 46%, #eefaff 5%, #c1ebf8 63%, transparent 64%);
}
.gq-sky {
    position: absolute;
    inset: 0;
    z-index: -1;
    pointer-events: none;
}
.gq-cloud {
    position: absolute;
    width: 28%;
    height: 13%;
    background:
        radial-gradient(circle at 22% 70%, #fffdf7 24%, transparent 25%),
        radial-gradient(circle at 47% 44%, #fffdf7 33%, transparent 34%),
        radial-gradient(circle at 73% 65%, #fffdf7 28%, transparent 29%);
    filter: drop-shadow(0 4px 0 #97cddd55);
}
.gq-cloud-left { left: 0; top: 15%; transform: rotate(-9deg); }
.gq-cloud-right { right: 0; top: 59%; transform: scale(.84) rotate(7deg); }
.gq-flight-trail {
    position: absolute;
    inset: 24% 0 21%;
    border: 2px dashed #549ca9;
    border-radius: 50%;
    transform: rotate(-24deg);
}
.gq-sparkle { position: absolute; color: #a47618; font: bold clamp(.75rem, 2vw, 1.7rem)/1 sans-serif; }
.gq-sparkle-left { left: 8%; top: 57%; }
.gq-sparkle-right { right: 20%; top: 4%; }
.gq-guide { position: relative; box-shadow: 0 4px 0 #d4ad535e; }
.gq-guide::before {
    content: "";
    position: absolute;
    top: -8px;
    left: calc(50% - 7px);
    width: 14px;
    height: 14px;
    background: inherit;
    border-top: 1.5px solid #d9bd70;
    border-left: 1.5px solid #d9bd70;
    transform: rotate(45deg);
}
@media (max-width: 760px) {
    .gq-flight-trail { border-width: 1px; }
    .gq-cloud { filter: none; }
    .gq-sparkle { font-size: .55rem; }
}

.geo-confetti {
    position: fixed;
    inset: 0;
    overflow: hidden;
    z-index: 9999;
    pointer-events: none;
}
.geo-confetti span {
    position: absolute;
    top: 55%;
    left: var(--origin);
    color: var(--color);
    font-size: 1.55rem;
    font-weight: 900;
    opacity: 0;
    animation: geo-confetti-burst 800ms ease-out var(--delay) both;
}
@keyframes geo-confetti-burst {
    0% { opacity: 0; transform: translate(0, 0) scale(.5); }
    12% { opacity: 1; }
    58% { opacity: 1; transform: translate(var(--dx), var(--peak)) rotate(125deg); }
    100% { opacity: 0; transform: translate(var(--dx), 14vh) rotate(265deg) scale(.8); }
}
@media (prefers-reduced-motion: reduce) {
    .geo-confetti { display: none; }
}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="geo-brand">GeoQuiz <small>세계 탐험 수첩</small></div>', unsafe_allow_html=True)

if st.session_state.get("last_error"):
    st.error(f"🚨 **API 또는 실행 오류가 발생했습니다!**\n\n`{st.session_state.last_error}`")

if not pending:
    st.success("탐험이 종료되었습니다! 왼쪽 사이드바에서 '처음부터 다시 시작'을 눌러 새로 시작할 수 있어요.")
    st.stop()

# Consume the effect once, even when solving the final question.
if st.session_state.pop("show_correct_confetti", False):
    colors = ("#eab044", "#0b9d85", "#e76686", "#8670d7", "#338acc")
    particles = []
    for origin, direction in ((4, 1), (96, -1)):
        for index in range(15):
            dx = direction * (7 + 3 * (index % 11))
            peak = -(12 + 3 * (index % 9))
            delay = 12 * (index // 3)
            shape = "★" if index % 3 == 0 else "▪"
            particles.append(
                f'<span style="--origin:{origin}%;--dx:{dx}vw;--peak:{peak}vh;'
                f'--delay:{delay}ms;--color:{colors[index % len(colors)]}">{shape}</span>'
            )
    st.markdown(
        '<div class="geo-confetti" aria-hidden="true">' + "".join(particles) + '</div>',
        unsafe_allow_html=True,
    )

ptype = pending.get("type")

# --- 01. 사용자 정보 입력 (온보딩) ---
if ptype == "onboarding":
    with st.container(key="gq_cover"):
        with st.container(key="gq_globe"):
            st.markdown(
                '<div class="globe-scene" role="img" aria-label="자전하는 탁상 지구본">'
                '<div class="gq-sky" aria-hidden="true"><span class="gq-flight-trail"></span>'
                '<span class="gq-cloud gq-cloud-left"></span><span class="gq-cloud gq-cloud-right"></span>'
                '<span class="gq-sparkle gq-sparkle-left">✦</span>'
                '<span class="gq-sparkle gq-sparkle-right">✧</span></div>'
                '<div class="globe-post"></div><div class="globe-base"></div>'
                '<div class="globe-axis"></div><div class="globe-sphere"><div class="gq-map-scroll">'
                f'<span class="gq-map-panel">{LAND_SHAPES}</span>'
                f'<span class="gq-map-panel">{LAND_SHAPES}</span></div></div>'
                '<div class="gq-friend" aria-hidden="true"><span class="gq-face"><i></i><b></b><i></i></span>'
                '<span class="gq-cheeks"></span><span class="gq-plane">🛩️</span></div></div>'
                '<p class="gq-guide">나는 지구본 뭉치야. 첫 단서를 같이 찾자!</p>',
                unsafe_allow_html=True,
            )
        with st.container(key="gq_form"):
            st.header("오늘은 어디로 떠나 볼까?")
            nickname = st.text_input("탐험가 이름", placeholder="예: 지우, 탐험왕")

            st.write("**몇 살이야?**")
            age_cols = st.container(key="gq_ages").columns(9)
            for idx, age_val in enumerate(range(5, 14)):
                btn_type = "primary" if st.session_state.selected_age == age_val else "secondary"
                age_label = f"✓ {age_val}세" if btn_type == "primary" else f"{age_val}세"
                if age_cols[idx].button(age_label, key=f"age_{age_val}", type=btn_type, use_container_width=True):
                    st.session_state.selected_age = age_val
                    st.rerun()

            st.write("**첫 번째 탐험을 골라 봐!**")
            cat_cols = st.container(key="gq_cards").columns(len(CATEGORIES))
            photos = {"건물":"buildings/stage_1/bld_1_1", "교통시설":"transport/stage_1/trf_1_2", "자연":"nature/stage_1/nat_1_1"}
            for idx, cat in enumerate(CATEGORIES):
                btn_type = "primary" if st.session_state.selected_category == cat else "secondary"
                image = Path(__file__).parent / "mock_data" / photos[cat] / "front.jpg"
                if image.is_file():
                    cat_cols[idx].image(str(image), use_container_width=True)
                label = f"{'✓ ' if btn_type == 'primary' else ''}{CATEGORY_ICONS[cat]} {cat}"
                if cat_cols[idx].button(label, key=f"cat_{cat}", type=btn_type, use_container_width=True):
                    st.session_state.selected_category = cat
                    st.rerun()


            if st.container(key="gq_start").button("🧭 첫 단서 찾으러 가기", type="primary", use_container_width=True):
                st.container(key="gq_depart").empty()
                _run_graph_with_status(
                    Command(
                        resume={
                            "nickname": nickname.strip() or "꼬마 탐험가",
                            "age": st.session_state.selected_age,
                            "category": st.session_state.selected_category,
                        }
                    ),
                    "🧠 LLM이 맞춤형 세계 나라 퀴즈와 거리뷰를 준비하고 있어요...",
                )
                st.rerun()

# --- 03. 단계별 로드뷰 문제 풀이 ---
elif ptype == "quiz":
    stage = state.get("current_stage", 1)
    q_idx = state.get("question_index", 0)
    stage_total = len(state.get("stage_questions") or [])
    total_solved = state.get("total_solved", 0)
    is_retry = state.get("is_retry_phase", False)

    m1, m2, m3 = st.columns(3)
    m1.metric("현재 단계", f"{stage}단계 / 3단계")
    m2.metric("현재 문항", f"{'🔁 재도전 ' if is_retry else ''}{q_idx + 1} / {stage_total}")
    m3.metric("해결한 장소", f"{total_solved} / 9 문항")
    st.progress(min(1.0, total_solved / 9.0))

    if state.get("last_feedback"):
        if state.get("last_action") == "correct":
            st.success(state["last_feedback"])
        else:
            st.info(state["last_feedback"])

    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        st.subheader("거리에서 단서를 찾아봐")

        # --- [Google Maps JS API StreetViewPanorama 주석 처리] ---
        # sv_lat = state.get("street_view_lat")
        # sv_lng = state.get("street_view_lng")
        # maps_key = _get_google_cloud_api_key()
        # if maps_key and sv_lat is not None and sv_lng is not None:
        #     panorama_html = f"""
        #     <div id="pano" style="width:100%; height:380px; border-radius:12px; overflow:hidden; background:#0f172a;"></div>
        #     <img id="pano-fallback" src="{state.get('street_view_uri', '')}" style="display:none; width:100%; border-radius:12px;" />
        #     <script>
        #       function showFallback() {{
        #         document.getElementById('pano').style.display = 'none';
        #         document.getElementById('pano-fallback').style.display = 'block';
        #       }}
        #       window.gm_authFailure = showFallback;
        #       function initPano() {{
        #         try {{
        #           new google.maps.StreetViewPanorama(document.getElementById('pano'), {{
        #             position: {{ lat: {float(sv_lat)}, lng: {float(sv_lng)} }},
        #             pov: {{ heading: {int(state.get('street_view_heading', 0))}, pitch: 5 }},
        #             zoom: 1,
        #             addressControl: false,
        #             showRoadLinks: true,
        #             panControl: true,
        #             zoomControl: true,
        #             fullscreenControl: true
        #           }});
        #         }} catch (e) {{
        #           showFallback();
        #         }}
        #       }}
        #     </script>
        #     <script async defer src="https://maps.googleapis.com/maps/api/js?key={maps_key}&callback=initPano" onerror="showFallback()"></script>
        #     """
        #     components.html(panorama_html, height=390)
        # else:
        #     st.image(state["street_view_uri"], use_container_width=True)

        q_id = (state.get("current_question") or {}).get("id", "")
        if st.session_state.get("sv_question_id") != q_id:
            st.session_state.sv_question_id = q_id
            st.session_state.sv_view = "front"

        sv_images = state.get("street_view_images") or {}
        current_view = st.session_state.get("sv_view", "front")
        view_labels = {"left": "왼쪽 시점", "front": "정면 시점", "right": "오른쪽 시점"}
        img_path = sv_images.get(current_view) or state.get("street_view_uri")
        if img_path:
            st.image(img_path, caption=f"현재 시점: {view_labels.get(current_view, '정면')}", use_container_width=True)

        v1, v2, v3 = st.columns(3)
        if v1.button("⬅️ 왼쪽 보기", type="primary" if current_view == "left" else "secondary", use_container_width=True):
            st.session_state.sv_view = "left"
            st.rerun()
        if v2.button("⬆️ 정면 보기", type="primary" if current_view == "front" else "secondary", use_container_width=True):
            st.session_state.sv_view = "front"
            st.rerun()
        if v3.button("➡️ 오른쪽 보기", type="primary" if current_view == "right" else "secondary", use_container_width=True):
            st.session_state.sv_view = "right"
            st.rerun()

        h1, h2 = st.columns(2)
        if h1.button(
            "🛰️ 힌트 1: 위성 위치 보기",
            type="primary" if state.get("hint1_used") else "secondary",
            use_container_width=True,
        ):
            _run_graph_with_status(
                Command(resume={"action": "hint1", "text": "위성 이미지로 위치 힌트를 보여줘"}),
                "🛰️ 위성 이미지로 지리적 위치를 불러오고 있어요...",
            )
            st.rerun()
        if h2.button(
            "💡 힌트 2: AI 정보 힌트",
            type="primary" if state.get("hint2_used") else "secondary",
            use_container_width=True,
        ):
            _run_graph_with_status(
                Command(resume={"action": "hint2", "text": "이 문제와 관련된 핵심 정보 힌트를 알려줘"}),
                "💡 AI가 문제 관련 핵심 힌트를 만들고 있어요...",
            )
            st.rerun()

        # 대화 분석 또는 힌트 버튼으로 요청한 힌트 표시
        if state.get("hint0_used"):
            st.info(f"📚 **배경 정보 힌트**\n\n{state.get('hint0_text', '')}")

        if state.get("hint1_used"):
            st.success(f"🛰️ **힌트 1: 위성 위치 힌트** — {state.get('satellite_zoom_label', '')}")
            st.image(state["satellite_uri"], use_container_width=True)
            if state.get("hint1_text"):
                st.write(state["hint1_text"])

        if state.get("hint2_used"):
            st.warning(f"💡 **힌트 2: AI 정보 힌트**\n\n{state.get('hint2_text', '')}")

    with right_col:
        st.subheader("지리 튜터")
        chat_box = st.container(height=420)
        with chat_box:
            for msg in state.get("messages") or []:
                if isinstance(msg, ToolMessage):
                    continue
                if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                    continue
                text = _extract_text(msg.content).strip()
                if not text or text == "[]":
                    continue
                role = "user" if isinstance(msg, HumanMessage) else "assistant"
                with st.chat_message(role):
                    st.markdown(text)

        st.caption("나라, 도시, 장소 이름 중 하나를 말해 봐. 힌트도 물어볼 수 있어!")
        user_msg = st.chat_input("답이나 질문을 입력해 줘")
        if user_msg:
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(user_msg)
                with st.chat_message("assistant"):
                    _run_graph_with_status(
                        Command(resume={"text": user_msg}),
                        "🕵️ 대화를 분석하고 답변/힌트를 준비하고 있어요...",
                    )
            if not st.session_state.last_error:
                updated_state = graph.get_state(_get_config()).values
                st.session_state.show_correct_confetti = (
                    updated_state.get("total_solved", 0) > state.get("total_solved", 0)
                )
            st.rerun()

# --- 04. 오답 학습 영상 시청 화면 (YouTube API) ---
elif ptype == "video_lesson":
    question = pending.get("question") or state.get("current_question") or {}
    video = pending.get("video") or state.get("current_video") or {}

    st.error(state.get("last_feedback") or "아쉬워요! 학습 영상을 보고 다시 도전해 보자!")
    st.subheader(f"📺 오답 학습 영상: {video.get('title', '')}")

    v_col, info_col = st.columns([1.25, 1.0], gap="large")
    with v_col:
        if video.get("url"):
            st.video(video["url"])
        st.caption(f"채널: {video.get('channel', 'YouTube')} | [YouTube에서 보기]({video.get('url', '')})")

    with info_col:
        st.info(f"🌍 **이 나라는 `{question.get('country')}`이에요!**")
        study_card = video.get("study_card") or pending.get("study_card") or {}
        if study_card.get("title"):
            st.success(f"🃏 **{study_card['title']}**\n\n{study_card.get('key_fact', '')}")
        st.write("**핵심 학습 포인트:**")
        for pt in video.get("study_points") or []:
            st.write(f"- {pt}")
        st.caption("※ 현재 단계의 나머지 문제를 모두 푼 뒤, 틀렸던 이 문제를 다시 풀게 됩니다!")

    if st.button("학습 마치고 다음으로", type="primary", use_container_width=True):
        _run_graph_with_status(
            Command(resume={"action": "video_done"}),
            "➡️ 다음 문제를 준비하고 있어요...",
        )
        st.rerun()

# --- 05. 학습 완료 축하 및 다른 카테고리 유도 ---
elif ptype == "completed":
    nickname = pending.get("nickname") or state.get("nickname", "꼬마 탐험가")
    finished_cat = pending.get("category") or state.get("category", "")
    remaining = pending.get("remaining_categories") or []

    if st.session_state.balloons_shown_for != finished_cat:
        st.balloons()
        st.session_state.balloons_shown_for = finished_cat

    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #eff6e9, #d1ebd8); color: #164f44;
                    border-radius: 16px; padding: 32px; text-align: center; border: 3px solid #70a28a;">
            <div style="font-size: 64px;">🏆🎉</div>
            <h2 style="margin: 8px 0;">축하해요, {escape(nickname)} 탐험가님!</h2>
            <p style="font-size: 18px; margin: 0;">
                <b>{CATEGORY_ICONS.get(finished_cat, '')} {finished_cat}</b> 테마 3단계 총 9문항을 모두 정복했어요!
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    if remaining:
        st.subheader("🌟 아직 완료하지 않은 다른 카테고리에도 도전해 볼까요?")
        cols = st.columns(len(remaining))
        for idx, cat in enumerate(remaining):
            if cols[idx].button(
                f"{CATEGORY_ICONS[cat]} {cat} 탐험 시작",
                key=f"next_cat_{cat}",
                type="primary",
                use_container_width=True,
            ):
                _run_graph_with_status(
                    Command(resume={"category": cat}),
                    f"🚀 '{cat}' 테마 문제를 생성하고 있어요...",
                )
                st.rerun()
    else:
        st.success("👑 와! 세 가지 주제를 전부 정복한 세계 최고 지리 탐험가가 되었어요!")
        if st.button("🎉 탐험 마무리하기", use_container_width=True):
            _run_graph(Command(resume="quit"))
            st.rerun()
