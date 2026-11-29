"""Streamlit prototype UI for GeoQuiz: Kids Street-View Detective Agent."""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from graph import graph

st.set_page_config(
    page_title="GeoQuiz: 어린이 거리 탐험 탐정",
    page_icon="🕵️",
    layout="wide",
)


NODE_LABELS: dict[str, str] = {
    "intake": "🪪 탐정 등록 정보 처리 완료",
    "practice": "🔍 연습 탐험 문제 생성 및 안내 완료",
    "difficulty_reasoning": "🧠 난이도 추론 및 새로운 탐험 장소 선정 완료",
    "street_view_tool": "🌍 Google Street View 거리 사진 로드 완료",
    "sign_analyzer": "🪧 [병렬 분석] 간판·문자 단서 추출 완료",
    "architecture_analyzer": "🏛️ [병렬 분석] 건축·문화 단서 추출 완료",
    "nature_analyzer": "🌿 [병렬 분석] 자연·기후 단서 추출 완료",
    "supervisor": "🧭 탐정 본부 수퍼바이저 단서 조율 완료",
    "storyteller": "📖 지리 튜터 스토리텔링 퀴즈 작성 완료",
    "guardrail_reflector": "🛡️ 안전·스포일러·눈높이 검수 완료",
    "guess_hitl": "🕵️ 추리 및 입력 의도 분석 완료",
    "camera_navigator": "📷 카메라 시점 이동 완료",
    "skip_problem": "⏭️ 이전 문제 정리 및 새 문제 초기화 완료",
    "reward": "🏅 사건 해결 & 지식 도감 카드 발급 완료",
    "video_remediation": "📺 맞춤형 지리 교육 영상 큐레이션 완료",
    "next_round_hitl": "🔄 다음 탐험 준비 완료",
}


def _get_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def _extract_interrupt(result: dict) -> dict | None:
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _format_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item["text"])
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and "text" in item
        ).strip()
    return str(content)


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
    """Stream graph updates inside st.status so the user sees each agent step in real time."""
    try:
        st.session_state.last_error = None
        pending = None
        with st.status(title, expanded=True) as status:
            st.write("🚀 탐정 본부 에이전트들을 호출하고 있어요...")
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
            status.update(label="✅ 답변 준비 완료!", state="complete", expanded=False)

        if pending is None:
            pending = _extract_pending_from_state()
        st.session_state.pending_interrupt = pending
    except Exception as e:
        st.session_state.last_error = f"{type(e).__name__}: {e}"


def init_session(force_reset: bool = False) -> None:
    if force_reset or "thread_id" not in st.session_state:
        st.session_state.thread_id = f"detective-{uuid.uuid4().hex[:8]}"
        st.session_state.pending_interrupt = None
        st.session_state.last_error = None
        _run_graph({"is_first_visit": True})


init_session()

st.title("🕵️ 어린이 거리 탐험 탐정 (GeoQuiz Detective)")
st.caption("Google Street View 단서를 탐색하며 지리와 문화를 배우는 멀티에이전트 탐험 게임")

with st.sidebar:
    st.header("🎮 게임 제어")
    if st.button("🔄 새 탐험 시작", use_container_width=True):
        init_session(force_reset=True)
        st.rerun()
    st.caption(f"Thread ID: `{st.session_state.thread_id}`")

snapshot = graph.get_state(_get_config())
state = snapshot.values or {}
pending = st.session_state.pending_interrupt

if st.session_state.get("last_error"):
    st.error(f"🚨 **API 또는 실행 오류가 발생했습니다!**\n\n`{st.session_state.last_error}`")

left_col, right_col = st.columns([1.3, 1.0], gap="large")

# --- Left Column: Street View Viewer & Detective Chat ---
with left_col:
    st.subheader("🌍 거리뷰 탐험 창")
    image_url = (pending or {}).get("image_url") or state.get("current_image_url")
    if image_url:
        st.image(
            image_url,
            caption=f"방위각: {state.get('heading', 0)}° | 시야각(FOV): {state.get('target_fov', 100)}°",
            use_container_width=True,
        )
    else:
        st.info("탐정 등록을 마치면 거리뷰 화면이 나타납니다!")

    # Quick camera & skip buttons during guess phase
    if pending and pending.get("type") == "guess":
        c1, c2, c3, c4, c5 = st.columns(5)
        if c1.button("⬅️ 왼쪽 보기", use_container_width=True):
            _run_graph_with_status(Command(resume="왼쪽 봐줘"), "📷 카메라를 왼쪽으로 돌리는 중...")
            st.rerun()
        if c2.button("➡️ 오른쪽 보기", use_container_width=True):
            _run_graph_with_status(Command(resume="오른쪽 봐줘"), "📷 카메라를 오른쪽으로 돌리는 중...")
            st.rerun()
        if c3.button("🔍 확대하기", use_container_width=True):
            _run_graph_with_status(Command(resume="확대해줘"), "🔍 화면을 확대하는 중...")
            st.rerun()
        if c4.button("🔭 넓게 보기", use_container_width=True):
            _run_graph_with_status(Command(resume="멀리 축소해줘"), "🔭 화면을 넓히는 중...")
            st.rerun()
        if c5.button("⏭️ 다른 문제", use_container_width=True):
            _run_graph_with_status(Command(resume="다른 문제 내줘"), "🗺️ 새로운 탐험 장소를 찾는 중...")
            st.rerun()

    st.subheader("💬 탐정 본부 대화창")
    chat_box = st.container(height=360)
    with chat_box:
        for msg in state.get("messages") or []:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(_format_text(msg.content))

        if pending:
            prompt_text = _format_text(pending.get("prompt") or pending.get("message") or "")
            # Avoid duplicating if already in messages
            existing_contents = {_format_text(m.content) for m in (state.get("messages") or []) if isinstance(m, AIMessage)}
            if prompt_text and prompt_text not in existing_contents:
                with st.chat_message("assistant"):
                    st.markdown(prompt_text)

    if pending:
        user_input = st.chat_input("답변이나 추리, 카메라 명령(예: '왼쪽 봐줘', '다른 문제')을 입력하세요!")
        if user_input:
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(user_input)
                with st.chat_message("assistant"):
                    _run_graph_with_status(
                        Command(resume=user_input),
                        "🕵️ 탐정 본부가 단서를 분석하고 답변을 준비하고 있어요...",
                    )
            st.rerun()
    else:
        st.success("이번 탐험이 종료되었습니다! 왼쪽 사이드바에서 '새 탐험 시작'을 눌러 다시 시작할 수 있어요.")

# --- Right Column: Agent Execution Logs & DetectiveState Visualization ---
with right_col:
    st.subheader("🧭 탐정 노트 & 에이전트 상태")

    p1, p2, p3 = st.columns(3)
    p1.metric("나이", f"{state.get('age', '-')}세")
    p2.metric("난이도", state.get("difficulty_level", "-"))
    p3.metric("오답 횟수", f"{state.get('attempt_count', 0)} / 3")

    with st.expander("🔍 병렬 시각 분석 단서 (VisualClues)", expanded=True):
        clues = state.get("visual_clues") or {}
        st.write("**간판·문자:**", clues.get("sign_and_text") or "-")
        st.write("**건축·문화:**", clues.get("architecture") or "-")
        st.write("**자연·기후:**", clues.get("nature_and_climate") or "-")
        st.write("**격리된 스포일러:**", ", ".join(clues.get("spoiler_keywords") or []) or "-")

    with st.expander("🛡️ 난이도 추론 & 안전 검수 루프 (Reflection)", expanded=True):
        st.write("**관심사:**", state.get("interest") or "-")
        st.write("**힌트 전략:**", state.get("hint_strategy") or "-")
        st.write("**검수 반성 횟수:**", state.get("reflection_count", 0))
        critiques = state.get("critique_history") or []
        if critiques:
            st.warning("검수 피드백 이력: " + " | ".join(critiques))

    with st.expander("🏅 지식 도감 & 학습 이력 (Cross-Episode)", expanded=True):
        cards = state.get("knowledge_cards") or []
        if cards:
            for card in cards:
                st.success(card)
        else:
            st.caption("아직 수집된 지식 카드가 없습니다.")

        weak = state.get("weak_themes") or []
        if weak:
            st.info("복습 필요 테마: " + ", ".join(weak))

        video = state.get("recommended_video")
        if video:
            st.markdown(f"**📺 추천 복습 영상:** [{video['title']}]({video['url']})")

    with st.expander("📜 실시간 에이전트 실행 로그", expanded=False):
        logs = state.get("execution_logs") or []
        for entry in reversed(logs[-25:]):
            st.text(entry)
