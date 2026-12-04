"""LangGraph nodes using real Google APIs (Gemini, Street View, Maps Satellite, YouTube)."""

import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from state import (
    CATEGORIES,
    QuizDialogDecision,
    QuizState,
    VideoSummaryPlan,
)

load_dotenv()

llm: Any = None


def _get_gemini_api_key() -> str | None:
    """Return the Google AI Studio API key for Gemini LLM."""
    return (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_AI_STUDIO_API_KEY")
    )


def _get_google_cloud_api_key() -> str | None:
    """Return the Google Cloud Console API key (AIza...) for Maps/YouTube APIs."""
    return (
        os.getenv("GOOGLE_MAPS_API_KEY")
        or os.getenv("GOOGLE_STREET_VIEW_API_KEY")
        or os.getenv("GOOGLE_CLOUD_API_KEY")
    )


def get_llm():
    """Return the configured Google Gemini chat model (lazy-initialized for testability)."""
    global llm
    if llm is None:
        api_key = _get_gemini_api_key()
        if not api_key:
            raise ValueError("GOOGLE_API_KEY (Google AI Studio 키)가 .env에 설정되어 있지 않습니다.")
        model_name = os.getenv("GEOQUIZ_MODEL", "gemini-3.5-flash-lite")
        kwargs: dict[str, Any] = {
            "model": model_name,
            "max_retries": 1,
            "google_api_key": api_key,
        }
        if "lite" not in model_name.lower():
            kwargs["thinking_level"] = "minimal"
            kwargs["temperature"] = 0.5
        llm = ChatGoogleGenerativeAI(**kwargs)
    return llm


def _log(msg: str) -> list[str]:
    return [msg]


# --- Real Google API Helpers ---


def fetch_street_view_image(lat: float, lng: float, heading: int = 0, fov: int = 90) -> dict[str, Any]:
    """Fetch a real outdoor Google Street View Static API URL after verifying panorama metadata."""
    api_key = _get_google_cloud_api_key()
    if not api_key:
        raise ValueError("GOOGLE_MAPS_API_KEY가 .env에 설정되어 있지 않습니다.")

    meta: dict[str, Any] = {}
    for radius in (500, 5000):
        meta_params = urllib.parse.urlencode(
            {"location": f"{lat},{lng}", "radius": radius, "source": "outdoor", "key": api_key}
        )
        meta_url = f"https://maps.googleapis.com/maps/api/streetview/metadata?{meta_params}"
        req = urllib.request.Request(meta_url, headers={"User-Agent": "geoquiz-detective/0.1"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            meta = json.load(resp)
        if meta.get("status") == "OK":
            break

    status = meta.get("status", "")
    if status != "OK":
        err_msg = meta.get("error_message", "API 키, 결제 설정 또는 좌표를 확인하세요.")
        raise RuntimeError(f"Google Street View API 오류 ({status}): {err_msg}")

    if meta.get("location"):
        lat = float(meta["location"]["lat"])
        lng = float(meta["location"]["lng"])

    params = urllib.parse.urlencode(
        {
            "size": "640x360",
            "location": f"{lat},{lng}",
            "heading": int(heading) % 360,
            "fov": max(30, min(110, int(fov))),
            "pitch": 0,
            "source": "outdoor",
            "radius": 500,
            "key": api_key,
        }
    )
    return {
        "image_url": f"https://maps.googleapis.com/maps/api/streetview?{params}",
        "lat": lat,
        "lng": lng,
    }


def fetch_satellite_image(lat: float, lng: float, continent: str, age: int) -> tuple[str, str]:
    """Build a Google Maps Static API satellite URL with age-based zoom level and verify access."""
    api_key = _get_google_cloud_api_key()
    if not api_key:
        raise ValueError("GOOGLE_MAPS_API_KEY가 .env에 설정되어 있지 않습니다.")

    if age <= 7:
        zoom = 6
        zoom_label = f"저학년 맞춤 확대 (zoom={zoom} · {continent})"
    elif age <= 10:
        zoom = 4
        zoom_label = f"중간 확대 (zoom={zoom} · {continent})"
    else:
        zoom = 3
        zoom_label = f"고학년 도전 (zoom={zoom} · {continent} 전체 중심)"

    params = urllib.parse.urlencode(
        {
            "center": f"{lat},{lng}",
            "zoom": zoom,
            "size": "640x360",
            "maptype": "satellite",
            "markers": f"color:red|{lat},{lng}",
            "key": api_key,
        }
    )
    url = f"https://maps.googleapis.com/maps/api/staticmap?{params}"

    # Verify the API key actually has Maps Static API enabled so errors are surfaced clearly
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "geoquiz-detective/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:200]
        raise RuntimeError(
            f"Google Maps Static API 오류 (HTTP {e.code}): "
            f"Google Cloud Console에서 'Maps Static API'가 활성화되어 있는지 확인하세요. ({detail})"
        ) from e

    return url, zoom_label


def _fetch_youtube_transcript(video_id: str) -> str:
    """Fetch Korean or English transcript for a YouTube video ID."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(video_id, languages=["ko", "en"])
        snippets = [entry.text for entry in transcript[:15]]
        return " ".join(snippets)
    except Exception:
        return ""


def search_educational_youtube(
    country: str,
    category: str,
    climate_hint: str,
    age: int,
) -> dict[str, Any]:
    """Search YouTube Data API v3 for a kid-friendly video and summarize study points with LLM."""
    api_key = os.getenv("YOUTUBE_API_KEY") or _get_google_cloud_api_key()
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY (또는 GOOGLE_MAPS_API_KEY)가 .env에 설정되어 있지 않습니다.")

    query = f"어린이 세계지리 {country} {category}".strip()
    params = urllib.parse.urlencode(
        {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": 1,
            "safeSearch": "strict",
            "relevanceLanguage": "ko",
            "key": api_key,
        }
    )
    url = f"https://www.googleapis.com/youtube/v3/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "geoquiz-detective/0.1"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.load(resp)

    items = data.get("items") or []
    if not items:
        raise RuntimeError(f"YouTube 검색 결과가 없습니다: '{query}'")

    item = items[0]
    video_id = item["id"]["videoId"]
    snippet = item["snippet"]
    transcript_text = _fetch_youtube_transcript(video_id)

    summary_plan: VideoSummaryPlan = get_llm().with_structured_output(VideoSummaryPlan).invoke(
        [
            SystemMessage(
                content=(
                    f"당신은 {age}세 어린이 지리 선생님입니다. "
                    "유튜브 영상 정보와 자막을 바탕으로 어린이가 해당 나라의 특징을 쉽게 기억할 수 있는 "
                    "핵심 학습 포인트 2~3가지를 짧고 친절하게 정리해 주세요."
                )
            ),
            HumanMessage(
                content=(
                    f"나라: {country}, 테마: {category}, 지리 특징: {climate_hint}\n"
                    f"영상 제목: {snippet.get('title')}\n"
                    f"영상 자막 발췌: {transcript_text or '자막 없음'}"
                )
            ),
        ]
    )

    return {
        "title": snippet.get("title", f"{country} 지리 탐험"),
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "channel": snippet.get("channelTitle", "교육 채널"),
        "study_points": summary_plan.study_points,
    }


# --- Workflow Nodes ---


def onboarding_node(state: QuizState) -> dict:
    """01. 사용자 정보 입력 (닉네임, 나이 5~13세, 관심사 카테고리 5개 중 선택)."""
    data = interrupt({"type": "onboarding"})

    nickname = str(data.get("nickname", "꼬마 탐험가")).strip() or "꼬마 탐험가"
    age = max(5, min(13, int(data.get("age", 9))))
    category = data.get("category", "자연")
    if category not in CATEGORIES:
        category = "자연"

    return {
        "nickname": nickname,
        "age": age,
        "category": category,
        "completed_categories": state.get("completed_categories") or [],
        "used_countries": state.get("used_countries") or [],
        "current_stage": 1,
        "question_index": 0,
        "wrong_queue": [],
        "is_retry_phase": False,
        "total_solved": 0,
        "last_feedback": "",
        "execution_logs": _log(f"[onboarding] 탐험가 등록: {nickname} ({age}세) / 카테고리: {category}"),
    }


QUIZ_BANK_PATH = Path(__file__).with_name("quiz_bank.json")


def load_stage_questions(category: str, stage: int) -> list[dict[str, Any]]:
    """Load 3 questions for the given category and stage from quiz_bank.json."""
    with QUIZ_BANK_PATH.open("r", encoding="utf-8") as f:
        bank = json.load(f)
    items = bank.get(category) or bank[CATEGORIES[0]]
    return [q for q in items if int(q.get("stage", 1)) == int(stage)]


def load_stage_node(state: QuizState) -> dict:
    """03-1. quiz_bank.json에서 현재 단계(1~3)의 3문항을 로드합니다."""
    category = state.get("category", CATEGORIES[0])
    stage = state.get("current_stage", 1)
    questions = load_stage_questions(category, stage)
    used_countries = list(state.get("used_countries") or [])
    new_used = list({*used_countries, *(q["country"] for q in questions)})

    return {
        "stage_questions": questions,
        "used_countries": new_used,
        "question_index": 0,
        "wrong_queue": [],
        "is_retry_phase": False,
        "execution_logs": _log(
            f"[load_stage] 문제 은행 로드 완료: '{category}' {stage}단계 ({[q['country'] for q in questions]})"
        ),
    }


def prepare_question_node(state: QuizState) -> dict:
    """03-2. 현재 문항의 실제 Google Street View 이미지와 나이별 위성사진을 로드합니다."""
    questions = state.get("stage_questions") or []
    idx = state.get("question_index", 0)
    question = questions[idx]
    age = state.get("age", 9)

    heading = int(question.get("heading", 0))
    sv = fetch_street_view_image(question["lat"], question["lng"], heading=heading, fov=90)
    sat_uri, zoom_label = fetch_satellite_image(
        sv["lat"], sv["lng"], question["continent"], age
    )

    stage = state.get("current_stage", 1)
    is_retry = state.get("is_retry_phase", False)
    intro_msg = (
        f"🔍 **{'[오답 재도전] ' if is_retry else ''}{stage}단계 {idx + 1}번 문제!**\n"
        "왼쪽 로드뷰 사진을 보고 어느 나라인지 맞혀보세요! "
        "(어렵거나 힌트가 필요하면 편하게 말해 주세요.)"
    )

    return {
        "current_question": question,
        "street_view_uri": sv["image_url"],
        "street_view_lat": sv["lat"],
        "street_view_lng": sv["lng"],
        "street_view_heading": heading,
        "satellite_uri": sat_uri,
        "satellite_zoom_label": zoom_label,
        "hint1_used": False,
        "hint1_text": "",
        "hint2_used": False,
        "hint2_text": "",
        "phase": "quiz",
        "messages": [AIMessage(content=intro_msg)],
        "execution_logs": _log(
            f"[prepare_question] {stage}단계 "
            f"{'재도전 ' if is_retry else ''}Google 이미지 로드 완료 ({question['country']})"
        ),
    }


def quiz_hitl_node(state: QuizState) -> dict:
    """03. 대화형 문제 풀이 HITL: 대화를 분석해 정답 판별 또는 필요 시 힌트 1(위성)/힌트 2(수도·기후) 제공."""
    question = state["current_question"]
    age = state.get("age", 9)
    category = state.get("category", "자연")
    hint1_used = state.get("hint1_used", False)
    hint2_used = state.get("hint2_used", False)

    payload = interrupt(
        {
            "type": "quiz",
            "stage": state.get("current_stage", 1),
            "question_index": state.get("question_index", 0),
            "stage_total": len(state.get("stage_questions") or []),
            "is_retry_phase": state.get("is_retry_phase", False),
        }
    )

    user_text = str(payload.get("text", "") if isinstance(payload, dict) else payload).strip()

    recent_msgs = state.get("messages") or []
    history_lines = []
    for m in recent_msgs[-6:]:
        role = "아이" if isinstance(m, HumanMessage) else "튜터"
        history_lines.append(f"{role}: {m.content}")
    history_str = "\n".join(history_lines)

    decision: QuizDialogDecision = get_llm().with_structured_output(QuizDialogDecision).invoke(
        [
            SystemMessage(
                content=(
                    f"당신은 {age}세 어린이와 함께 세계 나라 퀴즈를 푸는 다정한 지리 탐험 튜터입니다.\n"
                    f"현재 문제 정답 나라: {question['country']} (허용 별칭: {question.get('aliases', [])})\n"
                    f"수도: {question['capital']}, 대륙: {question['continent']}, 지리 특징: {question['climate_hint']}\n"
                    f"현재 힌트 사용 상태 -> 힌트1(위성사진) 제공됨: {hint1_used}, 힌트2(수도/기후) 제공됨: {hint2_used}\n\n"
                    "규칙:\n"
                    "1. 아이가 정답 나라를 말했으면(오타/유사표기/영어 포함) intent='guess_correct'.\n"
                    "2. 아이가 명백히 다른 나라 이름을 찍어 답했으면 intent='guess_wrong'.\n"
                    "3. 아이가 모르겠다거나 어렵다고 하거나 힌트/지도/위치를 원할 때:\n"
                    "   - 아직 hint1_used가 False이면 intent='need_hint1' (reply_message에 대륙·위치 힌트 설명, 나라 이름 금지!).\n"
                    "   - 이미 hint1_used가 True이거나 수도/기후/더 자세한 힌트를 원하면 intent='need_hint2' "
                    "(reply_message에 반드시 수도 이름과 기후·지리 특징을 포함하되, 정답 나라 이름은 절대 노출 금지!).\n"
                    "4. 단순 질문이나 대화면 intent='chat'으로 친절하게 답해주세요."
                )
            ),
            HumanMessage(content=f"최근 대화:\n{history_str}\n\n아이의 새 입력: {user_text}"),
        ]
    )

    intent = decision.intent
    if intent == "need_hint1" and hint1_used:
        intent = "need_hint2"

    if intent == "need_hint1":
        return {
            "hint1_used": True,
            "hint1_text": decision.reply_message,
            "last_action": "hint1",
            "last_feedback": f"🛰️ 힌트 1(위성사진): {decision.reply_message}",
            "messages": [HumanMessage(content=user_text), AIMessage(content=decision.reply_message)],
            "execution_logs": _log("[quiz_hitl] 대화 분석 -> 힌트 1(위성사진) 자동 제공"),
        }

    if intent == "need_hint2":
        return {
            "hint2_used": True,
            "hint2_text": decision.reply_message,
            "last_action": "hint2",
            "last_feedback": f"📝 힌트 2(수도·기후): {decision.reply_message}",
            "messages": [HumanMessage(content=user_text), AIMessage(content=decision.reply_message)],
            "execution_logs": _log("[quiz_hitl] 대화 분석 -> 힌트 2(수도/기후 텍스트) 자동 제공"),
        }

    if intent == "chat":
        return {
            "last_action": "chat",
            "last_feedback": decision.reply_message,
            "messages": [HumanMessage(content=user_text), AIMessage(content=decision.reply_message)],
            "execution_logs": _log(f"[quiz_hitl] 대화 분석 -> 일반 대화 응답 ('{user_text}')"),
        }

    if intent == "guess_correct":
        new_total = state.get("total_solved", 0) + 1
        return {
            "last_action": "correct",
            "total_solved": new_total,
            "last_feedback": f"🎉 {decision.reply_message}",
            "messages": [HumanMessage(content=user_text), AIMessage(content=f"🎉 {decision.reply_message}")],
            "execution_logs": _log(f"[quiz_hitl] 대화 분석 -> 정답! '{user_text}' -> {question['country']} ({new_total}/9)"),
        }

    wrong_queue = list(state.get("wrong_queue") or [])
    if all(w["country"] != question["country"] for w in wrong_queue):
        wrong_queue.append(question)

    video = search_educational_youtube(
        country=question["country"],
        category=category,
        climate_hint=question["climate_hint"],
        age=age,
    )

    return {
        "last_action": "wrong",
        "wrong_queue": wrong_queue,
        "current_video": video,
        "last_feedback": decision.reply_message,
        "messages": [HumanMessage(content=user_text), AIMessage(content=decision.reply_message)],
        "execution_logs": _log(f"[quiz_hitl] 대화 분석 -> 오답('{user_text}') -> YouTube 학습 영상 준비"),
    }


def video_lesson_node(state: QuizState) -> dict:
    """04. 오답 학습 영상 시청 HITL (YouTube Data API v3 검색 영상 제공)."""
    question = state["current_question"]
    video = state.get("current_video") or {}
    interrupt(
        {
            "type": "video_lesson",
            "question": question,
            "video": video,
        }
    )

    return {
        "phase": "video_lesson",
        "last_action": "video_done",
        "execution_logs": _log(f"[video_lesson] '{question['country']}' YouTube 학습 영상 시청 완료"),
    }


def advance_question_node(state: QuizState) -> dict:
    """04. 다음 문항으로 이동하거나, 단계 완료 시 틀린 문제 재도전/다음 단계/전체 완료로 분기합니다."""
    questions = state.get("stage_questions") or []
    next_idx = state.get("question_index", 0) + 1
    wrong_queue = list(state.get("wrong_queue") or [])
    current_stage = state.get("current_stage", 1)

    if next_idx < len(questions):
        return {
            "question_index": next_idx,
            "last_action": "next_question",
            "execution_logs": _log(f"[advance] 다음 문항({next_idx + 1}/{len(questions)})으로 이동"),
        }

    if wrong_queue:
        return {
            "stage_questions": wrong_queue,
            "wrong_queue": [],
            "question_index": 0,
            "is_retry_phase": True,
            "last_action": "next_question",
            "last_feedback": f"🔁 {current_stage}단계에서 틀렸던 {len(wrong_queue)}문제를 다시 풀어볼까요?",
            "execution_logs": _log(f"[advance] {current_stage}단계 오답 재도전 시작 ({len(wrong_queue)}문항)"),
        }

    if current_stage < 3:
        next_stage = current_stage + 1
        return {
            "current_stage": next_stage,
            "last_action": "next_stage",
            "last_feedback": f"🌟 {current_stage}단계 완료! 이제 {next_stage}단계로 올라가요!",
            "execution_logs": _log(f"[advance] {current_stage}단계 완료 -> {next_stage}단계 진입"),
        }

    completed = list(state.get("completed_categories") or [])
    cat = state.get("category", "")
    if cat and cat not in completed:
        completed.append(cat)

    return {
        "phase": "completed",
        "completed_categories": completed,
        "last_action": "all_completed",
        "execution_logs": _log(f"[advance] 3단계 총 9문항 모두 완료! (완료 카테고리: {completed})"),
    }


def complete_node(state: QuizState) -> dict:
    """05. 학습 완료 축하 및 다른 미완료 카테고리 선택 HITL."""
    completed = state.get("completed_categories") or []
    remaining = [c for c in CATEGORIES if c not in completed]

    choice = interrupt(
        {
            "type": "completed",
            "nickname": state.get("nickname", "꼬마 탐험가"),
            "category": state.get("category", ""),
            "completed_categories": completed,
            "remaining_categories": remaining,
        }
    )

    if isinstance(choice, dict):
        next_cat = choice.get("category")
    else:
        next_cat = str(choice).strip()

    if next_cat and next_cat in CATEGORIES:
        return {
            "category": next_cat,
            "current_stage": 1,
            "question_index": 0,
            "wrong_queue": [],
            "is_retry_phase": False,
            "total_solved": 0,
            "phase": "quiz",
            "last_action": "start_new_category",
            "last_feedback": f"🚀 새로운 '{next_cat}' 탐험을 시작해요!",
            "execution_logs": _log(f"[complete] 새로운 카테고리 선택: {next_cat}"),
        }

    return {
        "last_action": "quit",
        "execution_logs": _log("[complete] 탐험 종료"),
    }
