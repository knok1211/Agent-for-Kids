"""Streamlit UI for Kids Country Street-View Quiz (Google Gemini + Street View + Satellite + YouTube)."""

import uuid

import streamlit as st
# import streamlit.components.v1 as components  # [Google Maps JS API 주석 처리]
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph import graph
# from nodes import _get_google_cloud_api_key  # [Google Maps API 주석 처리]
from state import CATEGORIES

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

st.title("🌍 로드뷰로 떠나는 세계 나라 퀴즈 탐험")

if st.session_state.get("last_error"):
    st.error(f"🚨 **API 또는 실행 오류가 발생했습니다!**\n\n`{st.session_state.last_error}`")

if not pending:
    st.success("탐험이 종료되었습니다! 왼쪽 사이드바에서 '처음부터 다시 시작'을 눌러 새로 시작할 수 있어요.")
    st.stop()

ptype = pending.get("type")

# --- 01. 사용자 정보 입력 (온보딩) ---
if ptype == "onboarding":
    st.subheader("01. 탐험가 등록 & 관심사 선택")
    nickname = st.text_input("이름(닉네임)을 입력해 주세요", placeholder="예: 지우, 탐험왕")

    st.write("**나이를 선택해 주세요 (5세 ~ 13세)** — *나이에 따라 위성사진 힌트 확대 범위가 달라져요!*")
    age_cols = st.columns(9)
    for idx, age_val in enumerate(range(5, 14)):
        btn_type = "primary" if st.session_state.selected_age == age_val else "secondary"
        if age_cols[idx].button(f"{age_val}세", key=f"age_{age_val}", type=btn_type, use_container_width=True):
            st.session_state.selected_age = age_val
            st.rerun()

    st.write(f"**관심사 카테고리를 선택해 주세요 ({len(CATEGORIES)}개 중 1개)** — *3단계 총 9문항이 출제돼요!*")
    cat_cols = st.columns(len(CATEGORIES))
    for idx, cat in enumerate(CATEGORIES):
        btn_type = "primary" if st.session_state.selected_category == cat else "secondary"
        label = f"{CATEGORY_ICONS[cat]} {cat}"
        if cat_cols[idx].button(label, key=f"cat_{cat}", type=btn_type, use_container_width=True):
            st.session_state.selected_category = cat
            st.rerun()

    st.divider()
    if st.button("🚀 탐험 시작하기!", type="primary", use_container_width=True):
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
    m3.metric("전체 진행도", f"{total_solved} / 9 문항")
    st.progress(min(1.0, total_solved / 9.0))

    if state.get("last_feedback"):
        if state.get("last_action") == "correct":
            st.success(state["last_feedback"])
        else:
            st.info(state["last_feedback"])

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.subheader("📷 거리 로드뷰 (좌·우 버튼으로 둘러보세요!)")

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

        # 대화 분석 결과 사용자가 요청한 힌트만 선택적으로 표시
        if state.get("hint0_used"):
            st.info(f"📚 **역사 & 최근 이슈 힌트 (구글링 RAG)**\n\n{state.get('hint0_text', '')}")

        if state.get("hint1_used"):
            st.success(f"🛰️ **위성사진 힌트** — {state.get('satellite_zoom_label', '')}")
            st.image(state["satellite_uri"], use_container_width=True)
            if state.get("hint1_text"):
                st.write(state["hint1_text"])

        if state.get("hint2_used"):
            st.warning(f"📝 **기후 & 이미지 세부 단서 힌트**\n\n{state.get('hint2_text', '')}")

    with right_col:
        st.subheader("💬 지리 튜터 대화창")
        chat_box = st.container(height=420)
        with chat_box:
            for msg in state.get("messages") or []:
                role = "user" if isinstance(msg, HumanMessage) else "assistant"
                with st.chat_message(role):
                    st.markdown(msg.content)

        user_msg = st.chat_input("나라·도시·건물명 중 하나를 맞히거나 원하는 힌트('역사나 최근 이야기 알려줘', '위성사진 보여줘', '기후나 사진 모습 설명해줘')를 말해 보세요!")
        if user_msg:
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(user_msg)
                with st.chat_message("assistant"):
                    _run_graph_with_status(
                        Command(resume={"text": user_msg}),
                        "🕵️ 대화를 분석하고 답변/힌트를 준비하고 있어요...",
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

    if st.button("✅ 영상 시청 완료! 다음으로 이동", type="primary", use_container_width=True):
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
        <div style="background: linear-gradient(135deg, #fef3c7, #fde68a); color: #78350f;
                    border-radius: 16px; padding: 32px; text-align: center; border: 3px solid #f59e0b;">
            <div style="font-size: 64px;">🏆🎉</div>
            <h2 style="margin: 8px 0;">축하해요, {nickname} 탐험가님!</h2>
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
        st.success("👑 와! 5개 모든 카테고리를 전부 정복한 세계 최고 지리 탐험가가 되었어요!")
        if st.button("🎉 탐험 마무리하기", use_container_width=True):
            _run_graph(Command(resume="quit"))
            st.rerun()
