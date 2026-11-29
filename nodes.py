"""LangGraph node implementations and real-time API helpers for GeoQuiz Detective Agent."""

import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from state import (
    ArchitectureAnalysis,
    DetectiveState,
    DifficultyPlan,
    GuardrailResult,
    LearningRecord,
    NatureAnalysis,
    PracticePlacePlan,
    SignAnalysis,
    UserIntent,
)

load_dotenv()

# Swap or monkeypatch `llm` in tests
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


def _extract_text(content: Any) -> str:
    """Extract plain text from string or Gemini multimodal block list responses."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


# --- Real-time External API Helpers (Street View & YouTube) ---


def fetch_street_view_image(lat: float, lng: float, heading: int = 0, fov: int = 80) -> dict[str, Any]:
    """Fetch a real Google Street View Static API URL after verifying panorama metadata."""
    heading = int(heading) % 360
    fov = max(20, min(120, int(fov)))
    api_key = _get_google_cloud_api_key()
    if not api_key:
        raise ValueError(
            "GOOGLE_MAPS_API_KEY가 .env에 설정되어 있지 않습니다. "
            "(Google Cloud Console에서 Street View Static API가 활성화된 키를 입력해 주세요.)"
        )

    meta_params = urllib.parse.urlencode(
        {"location": f"{lat},{lng}", "radius": 5000, "key": api_key}
    )
    meta_url = f"https://maps.googleapis.com/maps/api/streetview/metadata?{meta_params}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "geoquiz-detective/0.1"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        meta = json.load(resp)

    status = meta.get("status", "")
    if status != "OK":
        err_msg = meta.get("error_message", "API 키, 결제 설정 또는 좌표를 확인하세요.")
        raise RuntimeError(f"Google Street View API 오류 ({status}): {err_msg}")

    if meta.get("location"):
        lat = float(meta["location"]["lat"])
        lng = float(meta["location"]["lng"])

    params = urllib.parse.urlencode(
        {
            "size": "640x480",
            "location": f"{lat},{lng}",
            "heading": heading,
            "fov": fov,
            "pitch": 0,
            "radius": 5000,
            "key": api_key,
        }
    )
    return {
        "image_url": f"https://maps.googleapis.com/maps/api/streetview?{params}",
        "metadata": {"lat": lat, "lng": lng, "heading": heading, "fov": fov},
    }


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


def search_educational_youtube(geo_concept: str, age: int, place_name: str = "") -> dict[str, Any]:
    """Search YouTube Data API v3 for a kid-friendly geography video and extract transcript."""
    api_key = os.getenv("YOUTUBE_API_KEY") or _get_google_cloud_api_key()
    if not api_key:
        raise ValueError(
            "YOUTUBE_API_KEY가 .env에 설정되어 있지 않습니다. "
            "(Google Cloud Console에서 YouTube Data API v3가 활성화된 키를 입력해 주세요.)"
        )

    query = f"어린이 세계지리 {place_name} {geo_concept}".strip()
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
    return {
        "title": snippet.get("title", f"{place_name} 지리 탐험"),
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "channel": snippet.get("channelTitle", "교육 채널"),
        "transcript_summary": transcript_text
        or f"{place_name}의 핵심 지리 개념인 '{geo_concept}'을 {age}세 눈높이에 맞춰 설명하는 영상입니다.",
    }


def _vision_or_text_messages(system_prompt: str, text_prompt: str, image_url: str) -> list:
    """Attach the Street View image URL for multimodal analysis."""
    if image_url.startswith("https://"):
        return [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    {"type": "text", "text": text_prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]
            ),
        ]
    return [SystemMessage(content=system_prompt), HumanMessage(content=text_prompt)]


# --- Phase 1: Onboarding & Difficulty Reasoning ---


def intake_node(state: DetectiveState) -> dict:
    """1. 탐정 등록 (HITL): 어린이의 나이와 관심사를 수집합니다."""
    answer = interrupt(
        {
            "type": "intake",
            "prompt": (
                "안녕, 꼬마 탐정! 세계 거리 탐험 본부에 온 걸 환영해!\n"
                "탐정 배지를 만들기 위해 **몇 살**인지, 그리고 **가장 좋아하는 것**(예: 공룡, 기차, 바다, 성)을 알려줘!"
            ),
        }
    )

    age = 9
    interest = "모험"

    if isinstance(answer, dict):
        age = int(answer.get("age", 9))
        interest = str(answer.get("interest", "모험")).strip() or "모험"
        raw_text = f"{age}살, 관심사: {interest}"
    else:
        raw_text = str(answer).strip()
        age_match = re.search(r"(\d+)", raw_text)
        if age_match:
            age = max(5, min(15, int(age_match.group(1))))
        cleaned = re.sub(r"\d+\s*살?", "", raw_text).replace(",", " ").strip()
        if cleaned:
            interest = cleaned

    return {
        "age": age,
        "interest": interest,
        "is_first_visit": True,
        "attempt_count": 0,
        "heading": 0,
        "target_fov": 100,
        "difficulty_level": "easy",
        "weak_themes": state.get("weak_themes") or [],
        "messages": [HumanMessage(content=raw_text)],
        "execution_logs": _log(f"[intake_node] 탐정 등록 완료 (나이: {age}세, 관심사: {interest})"),
    }


def practice_node(state: DetectiveState) -> dict:
    """2. 연습 탐험 에이전트 (HITL): 실시간으로 쉬운 연습 장소를 생성해 단서 탐색법을 안내합니다."""
    age = state.get("age", 9)
    interest = state.get("interest", "모험")

    structured_llm = get_llm().with_structured_output(PracticePlacePlan)
    plan: PracticePlacePlan = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "어린이(5~15세)가 처음 거리뷰 단서 찾기를 연습할 수 있도록, 대한민국(국내)의 아주 유명하고 "
                    "Google Street View가 잘 찍힌 랜드마크 1곳을 실시간으로 생성하세요. "
                    "intro_clues에는 정답 이름을 직접 말하지 말고 간판·건물·자연 단서를 1~2문장으로 적어주세요."
                )
            ),
            HumanMessage(content=f"어린이 나이: {age}세, 관심사: {interest}"),
        ]
    )

    sv = fetch_street_view_image(plan.lat, plan.lng, heading=0, fov=100)
    prompt = (
        f"🔍 **연습 탐험 시작!** ({interest} 탐정, {age}세)\n\n"
        "실전 사건에 나가기 전에 단서 찾는 법을 연습해 볼까요?\n"
        f"{plan.intro_clues}\n\n"
        "이 유명한 곳은 어디일까요?"
    )

    user_reply = interrupt(
        {
            "type": "practice",
            "image_url": sv["image_url"],
            "prompt": prompt,
            "place_name": plan.name,
        }
    )

    reply_text = str(user_reply).strip()
    aliases = [a.lower() for a in plan.aliases] + [plan.name.lower(), plan.country.lower()]
    is_hit = any(alias in reply_text.lower() for alias in aliases if alias)
    feedback = (
        "정답이에요! 간판, 건물, 자연 단서를 아주 잘 찾았어요! 이제 진짜 사건으로 출동해 볼까요?"
        if is_hit
        else f"아쉽지만 이곳은 '{plan.name} ({plan.country})'이었어요! 방금처럼 단서를 살펴보면 실전에서도 금방 찾을 수 있어요. 이제 진짜 사건으로 출발!"
    )

    return {
        "is_first_visit": False,
        "current_image_url": sv["image_url"],
        "target_place": {},
        "attempt_count": 0,
        "heading": 0,
        "hints_given": None,
        "critique_history": None,
        "messages": [
            AIMessage(content=prompt),
            HumanMessage(content=reply_text),
            AIMessage(content=feedback),
        ],
        "execution_logs": _log(f"[practice_node] 실시간 연습 문제({plan.name}) 완료 (정답여부: {is_hit})"),
    }


def difficulty_reasoning_node(state: DetectiveState) -> dict:
    """3. 난이도·학습목표 추론 에이전트: 실시간으로 새로운 탐험 장소와 난이도를 생성합니다."""
    age = state.get("age", 9)
    interest = state.get("interest", "모험")
    history: list[LearningRecord] = state.get("learning_history") or []
    weak_themes: list[str] = state.get("weak_themes") or []
    attempt_count = state.get("attempt_count", 0)
    current_place = state.get("target_place") or {}
    last_input = state.get("last_user_input", "")

    is_retry = attempt_count > 0 and bool(current_place)
    solved_names = [rec["place_name"] for rec in history]

    system_prompt = (
        "당신은 어린이 지리 탐정 게임의 '난이도 추론 및 실시간 문제 출제 에이전트'입니다.\n"
        "정해진 문제 은행 없이, 아이의 나이·관심사·학습 이력·취약 테마·요청 조건을 바탕으로 Google Street View가 존재하는 "
        "실제 야외 거리/랜드마크 좌표를 실시간으로 선정해 문제를 출제하세요.\n"
        "규칙:\n"
        "- 기본 출제 지역: 사용자가 해외/특정 외국(예: '해외', '일본', '유럽', '미국' 등)을 명시적으로 요청하지 않는 한, "
        "반드시 **대한민국(국내)**의 실제 거리/명소 중에서 문제를 출제하세요.\n"
        "- easy: target_fov=100 (유명한 랜드마크/도심), medium: target_fov=80, hard: target_fov=60 (독특한 지형/지역 특색 거리)\n"
        "- 이미 출제된 장소 목록과 겹치지 않는 새로운 장소를 고르세요.\n"
        "- 사용자가 특정 국가나 지역(예: '해외', '일본', '부산', '제주' 등)의 새 문제를 요청했다면 반드시 그 지역의 장소를 출제하세요.\n"
        "- weak_themes가 있다면 그 지리 개념을 복습할 수 있는 장소를 우선 선정하세요.\n"
        "- 오답 후 재진입(is_retry=True)이면 현재 장소(name, country, lat, lng, geo_concept, aliases)를 그대로 유지하되, "
        "난이도를 한 단계 낮추어(FOV 확대) 더 구체적인 시각 단서를 주도록 hint_strategy를 수정하세요."
    )

    user_prompt = (
        f"나이: {age}세, 관심사: {interest}\n"
        f"이미 출제한 장소: {solved_names}\n"
        f"이전 학습 기록: {history}\n"
        f"취약 테마: {weak_themes}\n"
        f"새 문제 요청 조건: {last_input if (not is_retry and last_input) else '없음'}\n"
        f"재시도 여부: {is_retry} (오답 횟수: {attempt_count}, 직전 오답: '{last_input}')\n"
        f"현재 장소: {current_place if is_retry else '신규 출제 필요'}"
    )

    structured_llm = get_llm().with_structured_output(DifficultyPlan)
    plan: DifficultyPlan = structured_llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    if is_retry:
        selected_place = current_place
    else:
        selected_place = {
            "name": plan.selected_place_name,
            "country": plan.country,
            "aliases": plan.aliases or [plan.selected_place_name, plan.country],
            "lat": plan.lat,
            "lng": plan.lng,
            "geo_concept": plan.geo_concept,
        }

    fov = (
        plan.target_fov
        if plan.target_fov in (60, 80, 100)
        else {"easy": 100, "medium": 80, "hard": 60}[plan.difficulty_level]
    )

    return {
        "difficulty_level": plan.difficulty_level,
        "target_fov": fov,
        "target_place": selected_place,
        "hint_strategy": plan.hint_strategy,
        "reflection_count": 0,
        "critique_history": None,
        "execution_logs": _log(
            f"[difficulty_reasoning_node] 실시간 문제 생성 -> 난이도={plan.difficulty_level}, FOV={fov}, 장소={selected_place['name']}"
        ),
    }


# --- Phase 2: Street View Tool & Parallel Visual Analysis ---


def street_view_tool_node(state: DetectiveState) -> dict:
    """4. Google Street View 수집 노드: 좌표/방위각/FOV 기반 이미지 URL 로드."""
    place = state.get("target_place") or {}
    lat = float(place["lat"])
    lng = float(place["lng"])
    heading = state.get("heading", 0)
    fov = state.get("target_fov", 80)

    sv = fetch_street_view_image(lat, lng, heading=heading, fov=fov)
    return {
        "current_image_url": sv["image_url"],
        "visual_clues": {
            "sign_and_text": "",
            "spoiler_keywords": [],
            "architecture": "",
            "nature_and_climate": "",
        },
        "execution_logs": _log(
            f"[street_view_tool_node] 이미지 로드 완료 (heading={heading}°, fov={fov}°)"
        ),
    }


def sign_analyzer_node(state: DetectiveState) -> dict:
    """5-A. 간판·문자 분석 (병렬 노드): 실시간 LLM으로 언어/간판 단서 및 스포일러 키워드 추출."""
    place = state.get("target_place") or {}
    image_url = state.get("current_image_url", "")
    heading = state.get("heading", 0)

    system_prompt = (
        "당신은 거리뷰의 간판과 문자 단서를 분석하는 탐정 에이전트입니다.\n"
        "장소의 실제 이름·국가명을 절대 sign_and_text에 노출하지 말고, 현지 언어 문자 특징이나 표지판 형태만 설명하세요.\n"
        "정답 지명과 국가명(한국어/영어)은 반드시 spoiler_keywords 리스트에 격리하세요."
    )
    text_prompt = (
        f"대상 장소: {place.get('name')} ({place.get('country')}), 좌표: ({place.get('lat')}, {place.get('lng')}), "
        f"카메라 방위각: {heading}°\n이 지역 거리에서 볼 수 있는 간판·표지판 언어 단서와 스포일러 키워드를 분석하세요."
    )

    res: SignAnalysis = get_llm().with_structured_output(SignAnalysis).invoke(
        _vision_or_text_messages(system_prompt, text_prompt, image_url)
    )
    spoilers = list({*res.spoiler_keywords, place.get("name", ""), place.get("country", "")} - {""})

    return {
        "visual_clues": {
            "sign_and_text": res.sign_and_text,
            "spoiler_keywords": spoilers,
        },
        "execution_logs": _log("[sign_analyzer_node] 실시간 간판·문자 단서 및 스포일러 키워드 추출 완료"),
    }


def architecture_analyzer_node(state: DetectiveState) -> dict:
    """5-B. 건축·문화 분석 (병렬 노드): 실시간 LLM으로 건물/도로/문화 단서 추출."""
    place = state.get("target_place") or {}
    image_url = state.get("current_image_url", "")
    heading = state.get("heading", 0)

    system_prompt = (
        "당신은 거리뷰의 건축과 문화 단서를 분석하는 탐정 에이전트입니다.\n"
        "정답 지명이나 국가명을 말하지 말고, 지붕 모양, 외벽 재질, 도로/교통 수단의 특징을 설명하세요."
    )
    text_prompt = (
        f"대상 장소: {place.get('name')} ({place.get('country')}), 지리 개념: {place.get('geo_concept')}, "
        f"카메라 방위각: {heading}°\n건축 및 문화적 단서를 추출하세요."
    )

    res: ArchitectureAnalysis = get_llm().with_structured_output(ArchitectureAnalysis).invoke(
        _vision_or_text_messages(system_prompt, text_prompt, image_url)
    )

    return {
        "visual_clues": {"architecture": res.architecture},
        "execution_logs": _log("[architecture_analyzer_node] 실시간 건축·문화 단서 추출 완료"),
    }


def nature_analyzer_node(state: DetectiveState) -> dict:
    """5-C. 자연·기후 분석 (병렬 노드): 실시간 LLM으로 식생/지형/기후 단서 추출."""
    place = state.get("target_place") or {}
    image_url = state.get("current_image_url", "")
    heading = state.get("heading", 0)

    system_prompt = (
        "당신은 거리뷰의 자연과 기후 단서를 분석하는 탐정 에이전트입니다.\n"
        "정답 지명이나 국가명을 말하지 말고, 가로수 종류, 바다/산 지형, 햇빛과 기후 특징을 설명하세요."
    )
    text_prompt = (
        f"대상 장소: {place.get('name')} ({place.get('country')}), 지리 개념: {place.get('geo_concept')}, "
        f"카메라 방위각: {heading}°\n자연 및 기후 단서를 추출하세요."
    )

    res: NatureAnalysis = get_llm().with_structured_output(NatureAnalysis).invoke(
        _vision_or_text_messages(system_prompt, text_prompt, image_url)
    )

    return {
        "visual_clues": {"nature_and_climate": res.nature_and_climate},
        "execution_logs": _log("[nature_analyzer_node] 실시간 자연·기후 단서 추출 완료"),
    }


# --- Phase 3: Supervisor, Storyteller & Guardrail Reflection Loop ---


def supervisor_node(state: DetectiveState) -> dict:
    """6. 탐정 본부 수퍼바이저: 단서, 난이도, 중복 힌트, 검수 피드백을 조율합니다."""
    hints_given = state.get("hints_given") or []
    critiques = state.get("critique_history") or []
    attempt_count = state.get("attempt_count", 0)
    base_strategy = state.get("hint_strategy", "")

    focus_order = ["건축/문화 단서", "자연/기후 단서", "간판/문자 단서"]
    focus_clue = focus_order[min(attempt_count, len(focus_order) - 1)]

    critique_note = f" | 이전 검수 피드백 반영 필수: {critiques[-1]}" if critiques else ""
    updated_strategy = (
        f"[이번 턴 핵심 단서: {focus_clue}] {base_strategy} "
        f"(이미 준 힌트 {len(hints_given)}개와 중복되지 않게 작성){critique_note}"
    )

    return {
        "hint_strategy": updated_strategy,
        "execution_logs": _log(
            f"[supervisor_node] 단서 조율 완료 (집중 단서={focus_clue}, 반성횟수={state.get('reflection_count', 0)})"
        ),
    }


def storyteller_node(state: DetectiveState) -> dict:
    """7. 지리 튜터 스토리텔러: 아이의 관심사를 반영해 교육적 퀴즈/힌트 초안을 작성합니다."""
    age = state.get("age", 9)
    interest = state.get("interest", "모험")
    place = state.get("target_place") or {}
    clues = state.get("visual_clues") or {}
    strategy = state.get("hint_strategy", "")
    critiques = state.get("critique_history") or []
    spoilers = clues.get("spoiler_keywords") or []

    system_prompt = (
        "당신은 어린이를 위한 다정한 '지리 튜터 스토리텔러'입니다.\n"
        f"대상 어린이: {age}세, 좋아하는 주제: '{interest}'.\n"
        "규칙:\n"
        f"1. 절대 다음 스포일러 단어를 직접 쓰지 마세요: {spoilers}\n"
        "2. 단순히 '어디일까요?'만 묻지 말고, 왜 그런 건물/자연이 나타나는지 지리·문화적 이유를 쉽고 재미있게 설명해 주세요.\n"
        "3. 아이가 좋아하는 주제를 비유로 살짝 녹여내고, '왼쪽/오른쪽 돌아보기'로 카메라를 움직여 볼 수도 있음을 안내하세요."
    )
    user_prompt = (
        f"지리 개념: {place.get('geo_concept')}\n"
        f"수집된 단서:\n"
        f"- 간판/문자: {clues.get('sign_and_text')}\n"
        f"- 건축/문화: {clues.get('architecture')}\n"
        f"- 자연/기후: {clues.get('nature_and_climate')}\n"
        f"수퍼바이저 지침: {strategy}\n"
        f"검수관 피드백(있다면 반드시 수정): {critiques[-1] if critiques else '없음'}"
    )

    response = get_llm().invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    draft = _extract_text(response.content)

    return {
        "draft_message": draft,
        "execution_logs": _log("[storyteller_node] 지리 퀴즈/힌트 초안 작성 완료"),
    }


def guardrail_reflector_node(state: DetectiveState) -> dict:
    """8. 안전·스포일러·눈높이 검수관 (Reflection Loop, 최대 3회)."""
    draft = state.get("draft_message", "")
    age = state.get("age", 9)
    clues = state.get("visual_clues") or {}
    spoilers: list[str] = clues.get("spoiler_keywords") or []
    reflection_count = state.get("reflection_count", 0)

    leaked = [kw for kw in spoilers if kw and kw.lower() in draft.lower()]
    if leaked:
        result = GuardrailResult(
            is_passed=False,
            critique=f"정답 스포일러 단어({', '.join(leaked)})가 직접 포함되었습니다. 지명을 빼고 단서만 설명하세요.",
        )
    else:
        structured_llm = get_llm().with_structured_output(GuardrailResult)
        result = structured_llm.invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이용 지리 퀴즈 검수관입니다.\n"
                        f"1) 스포일러 단어({spoilers})가 직간접적으로 노출되었는지,\n"
                        f"2) {age}세에게 너무 어려운 전문 용어/한자어가 없는지,\n"
                        "3) 어린이에게 안전하고 다정한 표현인지 검사하세요."
                    )
                ),
                HumanMessage(content=f"검수할 초안:\n{draft}"),
            ]
        )

    new_count = reflection_count + 1
    if not result.is_passed and new_count >= 3:
        sanitized = draft
        for kw in spoilers:
            if kw:
                sanitized = re.sub(re.escape(kw), "OO", sanitized, flags=re.IGNORECASE)
        return {
            "draft_message": sanitized,
            "is_safe_and_valid": True,
            "reflection_count": new_count,
            "hints_given": [sanitized],
            "messages": [AIMessage(content=sanitized)],
            "execution_logs": _log(
                f"[guardrail_reflector_node] 최대 검수 횟수({new_count}) 도달 -> 스포일러 마스킹 후 통과"
            ),
        }

    if result.is_passed:
        return {
            "is_safe_and_valid": True,
            "reflection_count": new_count,
            "hints_given": [draft],
            "messages": [AIMessage(content=draft)],
            "execution_logs": _log(f"[guardrail_reflector_node] 검수 합격 (시도 {new_count}회)"),
        }

    return {
        "is_safe_and_valid": False,
        "reflection_count": new_count,
        "critique_history": [result.critique],
        "execution_logs": _log(
            f"[guardrail_reflector_node] 검수 불합격 (시도 {new_count}회): {result.critique}"
        ),
    }


# --- Phase 4: Interactive Guessing, Camera Navigation, Reward & Video Remediation ---


def guess_hitl_node(state: DetectiveState) -> dict:
    """9. 추리 및 시점 탐색 (HITL): 사용자 입력을 받아 의도와 정답 여부를 판별합니다."""
    place = state.get("target_place") or {}
    attempt_count = state.get("attempt_count", 0)

    user_input = interrupt(
        {
            "type": "guess",
            "message": state.get("draft_message", ""),
            "image_url": state.get("current_image_url", ""),
            "attempt_count": attempt_count,
            "heading": state.get("heading", 0),
            "fov": state.get("target_fov", 80),
        }
    )

    text = str(user_input).strip()
    lowered = text.lower()
    aliases = [a.lower() for a in place.get("aliases", [])] + [
        place.get("name", "").lower(),
        place.get("country", "").lower(),
    ]

    camera_keywords = ["왼쪽", "오른쪽", "뒤", "돌려", "돌아", "확대", "줌", "가까이", "멀리", "축소", "카메라"]
    skip_keywords = ["포기", "모르겠", "패스", "다른 문제", "문제 바꿔", "새 문제", "skip", "pass", "give up"]
    is_problem_change_request = "문제" in lowered and any(w in lowered for w in ["내줘", "바꿔", "달라", "출제", "다른", "새", "줘"])
    if any(k in lowered for k in ["그만", "종료", "quit", "exit"]):
        intent = UserIntent(user_action="quit", reason="사용자가 종료를 요청함")
    elif any(k in lowered for k in skip_keywords) or is_problem_change_request:
        intent = UserIntent(user_action="skip_problem", reason="사용자가 문제 포기 또는 다른/특정 지역 문제 출제를 요청함")
    elif any(k in lowered for k in camera_keywords):
        h_delta = -90 if "왼쪽" in lowered else (90 if "오른쪽" in lowered else (180 if "뒤" in lowered else 0))
        f_delta = -20 if any(z in lowered for z in ["확대", "줌", "가까이"]) else (20 if any(z in lowered for z in ["멀리", "축소"]) else 0)
        intent = UserIntent(
            user_action="move_camera",
            camera_heading_delta=h_delta,
            camera_fov_delta=f_delta,
            reason="카메라 시점 이동 요청",
        )
    else:
        direct_hit = any(alias in lowered for alias in aliases if alias)
        structured_llm = get_llm().with_structured_output(UserIntent)
        intent = structured_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "어린이 지리 탐정의 입력을 분류하세요.\n"
                        f"정답 장소: {place.get('name')} (국가: {place.get('country')}, 허용 별칭: {aliases})\n"
                        "- 아이가 정답 지역이나 나라를 말했으면 user_action='guess', is_correct_guess=True로 판정하세요.\n"
                        "- 아이가 문제를 포기하거나 모르겠다고 하거나 다른 문제를 내달라고 하면 user_action='skip_problem'으로 판정하세요.\n"
                        "- 어린이 눈높이의 유사 표기도 정답으로 인정합니다."
                    )
                ),
                HumanMessage(content=text),
            ]
        )
        if direct_hit and intent.user_action == "guess":
            intent.is_correct_guess = True

    new_attempt = attempt_count + 1 if (intent.user_action == "guess" and not intent.is_correct_guess) else attempt_count

    return {
        "user_action": intent.user_action,
        "last_user_input": text,
        "attempt_count": new_attempt,
        "is_safe_and_valid": intent.is_correct_guess,
        "messages": [HumanMessage(content=text)],
        "execution_logs": _log(
            f"[guess_hitl_node] 입력='{text}' -> action={intent.user_action}, correct={intent.is_correct_guess}, attempts={new_attempt}"
        ),
    }


def camera_navigator_node(state: DetectiveState) -> dict:
    """10. 카메라 탐색 에이전트: 발화를 해석해 heading/target_fov를 조정합니다."""
    text = state.get("last_user_input", "").lower()
    heading = state.get("heading", 0)
    fov = state.get("target_fov", 80)

    if "왼쪽" in text:
        heading = (heading - 90) % 360
    elif "오른쪽" in text:
        heading = (heading + 90) % 360
    elif "뒤" in text:
        heading = (heading + 180) % 360

    if any(w in text for w in ["확대", "줌", "가까이"]):
        fov = max(30, fov - 20)
    elif any(w in text for w in ["멀리", "축소"]):
        fov = min(110, fov + 20)

    return {
        "heading": heading,
        "target_fov": fov,
        "execution_logs": _log(f"[camera_navigator_node] 카메라 이동 -> heading={heading}°, fov={fov}°"),
    }


def skip_problem_node(state: DetectiveState) -> dict:
    """10-S. 문제 포기/변경 노드: 현재 문제의 정답을 알려주고 새 문제를 출제할 수 있도록 초기화합니다."""
    place = state.get("target_place") or {}
    place_name = place.get("name", "알 수 없는 장소")
    country = place.get("country", "")
    concept = place.get("geo_concept", "세계 지리")
    attempts_used = state.get("attempt_count", 0)

    guide_msg = (
        f"⏭️ **괜찮아요! 탐정 본부가 새로운 사건을 준비할게요.**\n"
        f"방금 장소의 정답은 **{place_name} ({country})**이었답니다.\n"
        f"💡 핵심 지리 개념: **{concept}**\n\n"
        "이번 주제는 복습 노트에 담아두고, 바로 다른 장소로 출동할게요!"
    )

    weak_themes = list(state.get("weak_themes") or [])
    if concept and concept not in weak_themes:
        weak_themes.append(concept)

    record: LearningRecord = {
        "place_name": place_name,
        "geo_concept": concept,
        "is_solved": False,
        "attempts_used": attempts_used,
    }

    return {
        "learning_history": [record],
        "weak_themes": weak_themes,
        "attempt_count": 0,
        "heading": 0,
        "target_place": {},
        "hints_given": None,
        "critique_history": None,
        "recommended_video": None,
        "messages": [AIMessage(content=guide_msg)],
        "execution_logs": _log(f"[skip_problem_node] 문제 포기/변경 -> 정답 안내({place_name}) 및 새 문제 초기화"),
    }


def reward_node(state: DetectiveState) -> dict:
    """10-A. 사건 해결 & 지식 카드 발급."""
    place = state.get("target_place") or {}
    attempts_used = state.get("attempt_count", 0) + 1
    card = f"🏅 [{place.get('name')}] {place.get('geo_concept')} (국가: {place.get('country')})"
    record: LearningRecord = {
        "place_name": place.get("name", ""),
        "geo_concept": place.get("geo_concept", ""),
        "is_solved": True,
        "attempts_used": attempts_used,
    }

    celebration = (
        f"🎉 **사건 해결! 대단해요, 꼬마 탐정님!**\n"
        f"정답은 **{place.get('name')} ({place.get('country')})**이에요!\n\n"
        f"🃏 **새로운 지식 도감 카드 획득**: {card}"
    )

    return {
        "knowledge_cards": [card],
        "learning_history": [record],
        "messages": [AIMessage(content=celebration)],
        "execution_logs": _log(f"[reward_node] 사건 해결! 지식 카드 발급: {card}"),
    }


def video_remediation_node(state: DetectiveState) -> dict:
    """10-B. 교육 영상 큐레이션 & 단서 매칭 (3회 오답 구제)."""
    place = state.get("target_place") or {}
    age = state.get("age", 9)
    clues = state.get("visual_clues") or {}

    video = search_educational_youtube(
        geo_concept=place.get("geo_concept", "세계 지리"),
        age=age,
        place_name=place.get("name", ""),
    )

    explanation = (
        f"📺 **아쉽지만 3번의 기회를 다 썼어요! 탐정 본부 특급 영상 복습 시간!**\n"
        f"이곳의 정답은 **{place.get('name')} ({place.get('country')})**이었답니다.\n\n"
        f"▶ 추천 영상: [{video['title']}]({video['url']}) ({video['channel']})\n"
        f"💡 **단서 1:1 연결 해설**: {video['transcript_summary']}\n"
        f"방금 거리뷰에서 보았던 **{clues.get('architecture', '건물 모습')}**과 "
        f"**{clues.get('nature_and_climate', '자연환경')}**이 바로 '{place.get('geo_concept')}'의 증거랍니다!"
    )

    weak_themes = list(state.get("weak_themes") or [])
    concept = place.get("geo_concept", "")
    if concept and concept not in weak_themes:
        weak_themes.append(concept)

    record: LearningRecord = {
        "place_name": place.get("name", ""),
        "geo_concept": concept,
        "is_solved": False,
        "attempts_used": 3,
    }

    return {
        "recommended_video": {**video, "matched_explanation": explanation},
        "weak_themes": weak_themes,
        "learning_history": [record],
        "messages": [AIMessage(content=explanation)],
        "execution_logs": _log(f"[video_remediation_node] 교육 영상 추천 및 취약 테마 등록: {concept}"),
    }


def next_round_hitl_node(state: DetectiveState) -> dict:
    """13. 다음 탐험 여부 결정 (HITL): 라운드 변수를 초기화하되 누적 학습 상태는 유지합니다."""
    answer = interrupt(
        {
            "type": "next_round",
            "prompt": "다음 사건으로 계속 탐험할까요? ('다음' 또는 '종료'를 입력해 주세요)",
        }
    )

    text = str(answer).strip().lower()
    wants_quit = any(w in text for w in ["종료", "그만", "아니", "n", "no", "quit", "exit"])
    action = "quit" if wants_quit else "next_round"

    return {
        "user_action": action,
        "last_user_input": text,
        "attempt_count": 0,
        "heading": 0,
        "target_place": {},
        "hints_given": None,
        "critique_history": None,
        "recommended_video": None,
        "messages": [HumanMessage(content=text)],
        "execution_logs": _log(f"[next_round_hitl_node] 다음 탐험 선택: {action}"),
    }
