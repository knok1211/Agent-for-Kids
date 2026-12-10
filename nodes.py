"""LangGraph nodes using real Google APIs (Gemini, Street View, Maps Satellite, YouTube)."""

import json
import os
import re
import tempfile
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from state import (
    CATEGORIES,
    GuardrailResult,
    QuizDialogDecision,
    QuizState,
    StudyCardPlan,
    VideoSelectionPlan,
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
    return str(content).strip() if content is not None else ""


# --- Real Google API Helpers ---


# --- [Google Maps API 주석 처리: mock_data로 교체됨] ---
# def fetch_street_view_image(lat: float, lng: float, heading: int = 0, fov: int = 90) -> dict[str, Any]:
#     """Fetch a real outdoor Google Street View Static API URL after verifying panorama metadata."""
#     api_key = _get_google_cloud_api_key()
#     if not api_key:
#         raise ValueError("GOOGLE_MAPS_API_KEY가 .env에 설정되어 있지 않습니다.")
#
#     meta: dict[str, Any] = {}
#     for radius in (500, 5000):
#         meta_params = urllib.parse.urlencode(
#             {"location": f"{lat},{lng}", "radius": radius, "source": "outdoor", "key": api_key}
#         )
#         meta_url = f"https://maps.googleapis.com/maps/api/streetview/metadata?{meta_params}"
#         req = urllib.request.Request(meta_url, headers={"User-Agent": "geoquiz-detective/0.1"})
#         with urllib.request.urlopen(req, timeout=10) as resp:
#             meta = json.load(resp)
#         if meta.get("status") == "OK":
#             break
#
#     status = meta.get("status", "")
#     if status != "OK":
#         err_msg = meta.get("error_message", "API 키, 결제 설정 또는 좌표를 확인하세요.")
#         raise RuntimeError(f"Google Street View API 오류 ({status}): {err_msg}")
#
#     if meta.get("location"):
#         lat = float(meta["location"]["lat"])
#         lng = float(meta["location"]["lng"])
#
#     params = urllib.parse.urlencode(
#         {
#             "size": "640x360",
#             "location": f"{lat},{lng}",
#             "heading": int(heading) % 360,
#             "fov": max(30, min(110, int(fov))),
#             "pitch": 0,
#             "source": "outdoor",
#             "radius": 500,
#             "key": api_key,
#         }
#     )
#     return {
#         "image_url": f"https://maps.googleapis.com/maps/api/streetview?{params}",
#         "lat": lat,
#         "lng": lng,
#     }
#
#
# def fetch_satellite_image(lat: float, lng: float, continent: str, age: int) -> tuple[str, str]:
#     """Build a Google Maps Static API satellite URL with age-based zoom level and verify access."""
#     api_key = _get_google_cloud_api_key()
#     if not api_key:
#         raise ValueError("GOOGLE_MAPS_API_KEY가 .env에 설정되어 있지 않습니다.")
#
#     if age <= 7:
#         zoom = 6
#         zoom_label = f"저학년 맞춤 확대 (zoom={zoom} · {continent})"
#     elif age <= 10:
#         zoom = 4
#         zoom_label = f"중간 확대 (zoom={zoom} · {continent})"
#     else:
#         zoom = 3
#         zoom_label = f"고학년 도전 (zoom={zoom} · {continent} 전체 중심)"
#
#     params = urllib.parse.urlencode(
#         {
#             "center": f"{lat},{lng}",
#             "zoom": zoom,
#             "size": "640x360",
#             "maptype": "satellite",
#             "markers": f"color:red|{lat},{lng}",
#             "key": api_key,
#         }
#     )
#     url = f"https://maps.googleapis.com/maps/api/staticmap?{params}"
#
#     req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "geoquiz-detective/0.1"})
#     try:
#         with urllib.request.urlopen(req, timeout=10):
#             pass
#     except urllib.error.HTTPError as e:
#         detail = e.read().decode("utf-8", "ignore")[:200]
#         raise RuntimeError(
#             f"Google Maps Static API 오류 (HTTP {e.code}): "
#             f"Google Cloud Console에서 'Maps Static API'가 활성화되어 있는지 확인하세요. ({detail})"
#         ) from e
#
#     return url, zoom_label


MOCK_DATA_DIR = Path(__file__).with_name("mock_data")
MOCK_MANIFEST_PATH = MOCK_DATA_DIR / "manifest.json"
if not MOCK_MANIFEST_PATH.is_file():
    MOCK_MANIFEST_PATH = MOCK_DATA_DIR / "buildings" / "manifest.json"


def build_age_zoomed_satellite_image(
    sat_path: Path,
    age: int,
    question_id: str,
    continent: str,
    lat: float,
    lng: float,
) -> tuple[str, str]:
    """Return an age-appropriate zoomed satellite image path and label from local mock_data."""
    coord_suffix = f"{continent} (위도 {lat:.2f}°, 경도 {lng:.2f}°)"
    if age <= 7:
        tier, crop_ratio = "low", 0.45
        zoom_label = f"저학년 맞춤 확대 (가까이 보기) · {coord_suffix}"
    elif age <= 10:
        tier, crop_ratio = "mid", 0.72
        zoom_label = f"중간 범위 확대 · {coord_suffix}"
    else:
        return str(sat_path), f"고학년 도전 (전체 범위 보기) · {coord_suffix}"

    cache_dir = Path(tempfile.gettempdir()) / "geoquiz_satellite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / f"{question_id}_{tier}.jpg"

    if not cached_path.is_file() or cached_path.stat().st_mtime < sat_path.stat().st_mtime:
        from PIL import Image

        with Image.open(sat_path) as img:
            w, h = img.size
            cw, ch = max(1, int(w * crop_ratio)), max(1, int(h * crop_ratio))
            left = (w - cw) // 2
            top = (h - ch) // 2
            cropped = img.crop((left, top, left + cw, top + ch)).resize(
                (w, h), Image.Resampling.LANCZOS
            )
            cropped.save(cached_path, format="JPEG", quality=92)

    return str(cached_path), zoom_label


def load_mock_entry(question_id: str) -> dict[str, Any]:
    """Load local mock images and hint metadata for a question ID from mock_data/manifest.json."""
    with MOCK_MANIFEST_PATH.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    for item in manifest.get("questions", []):
        if item.get("id") == question_id:
            return item
    raise KeyError(f"mock_data/manifest.json에서 문제 ID '{question_id}'를 찾을 수 없습니다.")


def retrieve_google_rag_context(question: dict[str, Any]) -> str:
    """Retrieve Wikipedia summary for RAG-based background hint (excluding unrelated news)."""
    aliases = question.get("aliases") or []
    landmark_kw = next((a for a in aliases if a != question.get("country")), question.get("country", ""))

    parts: list[str] = []
    try:
        wiki_url = f"https://ko.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(landmark_kw)}"
        req = urllib.request.Request(wiki_url, headers={"User-Agent": "geoquiz-detective/0.1"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            wiki = json.load(resp)
        if wiki.get("extract"):
            parts.append(f"[백과사전] {wiki['extract'][:350]}")
    except Exception:
        pass

    return "\n".join(parts)


@tool
def google_rag_search_tool(country: str, landmark: str) -> str:
    """Search Wikipedia and Google News RSS for historical facts and recent issues about a country or landmark."""
    return retrieve_google_rag_context({"country": country, "aliases": [country, landmark]}) or (
        "추가 검색 결과가 없어 기본 배경 노트를 참고합니다."
    )


rag_tools = [google_rag_search_tool]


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


def _pick_landmark_keyword(country: str, aliases: list[str] | None) -> str:
    """Pick the most descriptive Korean landmark/city alias distinct from the country name."""
    candidates = [
        a.strip()
        for a in (aliases or [])
        if a and a.strip() != country and re.search(r"[가-힣]", a)
    ]
    return max(candidates, key=len) if candidates else ""


def _select_best_youtube_item(
    items: list[dict[str, Any]],
    country: str,
    aliases: list[str] | None = None,
    category: str = "",
) -> tuple[dict[str, Any], int]:
    """Score YouTube results, prioritizing titles containing country, place, and building/category."""
    country_kw = country.strip().lower()
    alias_kws = [
        a.strip().lower()
        for a in (aliases or [])
        if a and len(a.strip()) >= 2 and a.strip().lower() != country_kw
    ]
    cat_kw = category.strip().lower()

    best_item = items[0]
    best_score = -999
    for item in items:
        snippet = item.get("snippet") or {}
        title = str(snippet.get("title", "")).lower()
        desc = str(snippet.get("description", "")).lower()

        score = 0
        has_country_title = bool(country_kw and country_kw in title)
        matched_aliases_title = [kw for kw in alias_kws if kw in title]
        matched_aliases_desc = [kw for kw in alias_kws if kw in desc]
        has_cat_title = bool(cat_kw and cat_kw in title)

        if has_country_title:
            score += 5
        elif country_kw and country_kw in desc:
            score += 2

        if matched_aliases_title:
            # Distinct non-country aliases (e.g. city/place + building/landmark) in title
            score += 4 * min(2, len(matched_aliases_title))
        elif matched_aliases_desc:
            score += 1

        if has_cat_title:
            score += 2
        elif cat_kw and cat_kw in desc:
            score += 1

        # Bonus when country + multiple place/building clues all appear in the title
        if has_country_title and len(matched_aliases_title) >= 2:
            score += 6
        elif has_country_title and matched_aliases_title:
            score += 3

        if "대륙" in title and not (has_country_title or matched_aliases_title):
            score -= 3

        if score > best_score:
            best_score = score
            best_item = item
    return best_item, best_score


def _select_youtube_item_with_llm(
    items: list[dict[str, Any]],
    country: str,
    category: str,
    age: int,
    aliases: list[str] | None = None,
) -> dict[str, Any] | None:
    """Use LLM to vet YouTube candidate titles/descriptions for country/place/building relevance and kid safety."""
    landmark = _pick_landmark_keyword(country, aliases)
    alias_list = ", ".join(dict.fromkeys(a.strip() for a in (aliases or []) if a and a.strip()))
    candidate_lines = []
    for idx, item in enumerate(items[:8]):
        snippet = item.get("snippet") or {}
        title = str(snippet.get("title", "")).strip()
        channel = str(snippet.get("channelTitle", "")).strip()
        desc = str(snippet.get("description", "")).strip().replace("\n", " ")[:120]
        candidate_lines.append(f"[{idx}] 제목: {title} | 채널: {channel} | 설명: {desc}")

    try:
        plan: VideoSelectionPlan = get_llm().with_structured_output(VideoSelectionPlan).invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이 지리 교육 콘텐츠 검수관입니다.\n"
                        f"목표 나라(국명): {country}"
                        + (f" | 핵심 장소: {landmark}" if landmark else "")
                        + (f" | 관련 지명·건물명: [{alias_list}]" if alias_list else "")
                        + f" | 카테고리: {category}\n"
                        "후보 영상 목록의 제목·설명·카테고리를 검수하여 아래 기준을 만족하는 가장 좋은 영상 1개의 번호(selected_index)를 고르세요.\n"
                        "1. [최우선] 제목과 설명/카테고리에 국명, 지명(도시), 건물·장소명이 모두(또는 가장 많이) 포함된 영상을 최우선으로 선택할 것.\n"
                        "2. 대륙 전체 소개나 엉뚱한 나라가 아니라, 목표 나라와 해당 지명·건물을 직접 다루는 영상일 것.\n"
                        "3. 어린이에게 유익하고 안전할 것 (자극적/폭력적/선정적/정치적/낚시성 제목 제외).\n"
                        "적합한 영상이 하나도 없으면 selected_index=-1을 반환하세요."
                    )
                ),
                HumanMessage(content="후보 영상 목록:\n" + "\n".join(candidate_lines)),
            ]
        )
        if 0 <= plan.selected_index < len(items[:8]):
            return items[plan.selected_index]
        return None
    except Exception:
        return None


def _filter_playable_youtube_items(
    items: list[dict[str, Any]],
    api_key: str,
) -> list[dict[str, Any]]:
    """Filter YouTube search items to those that are public, embeddable, and not blocked in KR."""
    video_ids = [
        it["id"]["videoId"]
        for it in items
        if (it.get("id") or {}).get("videoId")
    ]
    if not video_ids:
        return []

    params = urllib.parse.urlencode(
        {
            "part": "status,contentDetails",
            "id": ",".join(video_ids),
            "key": api_key,
        }
    )
    url = f"https://www.googleapis.com/youtube/v3/videos?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "geoquiz-detective/0.1"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp)
    except Exception:
        return items

    playable_ids: set[str] = set()
    for v in data.get("items") or []:
        vid = v.get("id")
        status = v.get("status") or {}
        content_details = v.get("contentDetails") or {}
        restriction = content_details.get("regionRestriction") or {}
        blocked = restriction.get("blocked") or []
        allowed = restriction.get("allowed")

        is_public = status.get("privacyStatus", "public") in ("public", "unlisted")
        is_embeddable = status.get("embeddable", True) is True
        is_processed = status.get("uploadStatus", "processed") == "processed"
        is_kr_allowed = ("KR" not in blocked) and (allowed is None or "KR" in allowed)

        if vid and is_public and is_embeddable and is_processed and is_kr_allowed:
            playable_ids.add(vid)

    return [it for it in items if (it.get("id") or {}).get("videoId") in playable_ids]


def search_educational_youtube(
    country: str,
    category: str,
    climate_hint: str,
    age: int,
    aliases: list[str] | None = None,
) -> dict[str, Any]:
    """Search YouTube Data API v3 for a country/landmark-specific kid-friendly video and summarize it."""
    api_key = os.getenv("YOUTUBE_API_KEY") or _get_google_cloud_api_key()
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY (또는 GOOGLE_MAPS_API_KEY)가 .env에 설정되어 있지 않습니다.")

    landmark = _pick_landmark_keyword(country, aliases)
    queries: list[str] = []
    if landmark:
        queries.append(f"{country} {landmark} 어린이".strip())
    queries.append(f"{country} {category} 어린이 지리".strip())
    queries.append(f"{country} 여행 문화 어린이".strip())

    best_item: dict[str, Any] | None = None
    best_score = -999
    last_query = queries[0]

    for query in queries:
        last_query = query
        params = urllib.parse.urlencode(
            {
                "part": "snippet",
                "q": query,
                "type": "video",
                "videoEmbeddable": "true",
                "maxResults": 8,
                "safeSearch": "strict",
                "relevanceLanguage": "ko",
                "key": api_key,
            }
        )
        url = f"https://www.googleapis.com/youtube/v3/search?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "geoquiz-detective/0.1"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp)

        items = [it for it in (data.get("items") or []) if (it.get("id") or {}).get("videoId")]
        items = _filter_playable_youtube_items(items, api_key)
        if not items:
            continue

        llm_picked = _select_youtube_item_with_llm(items, country, category, age, aliases)
        if llm_picked is not None:
            best_item = llm_picked
            break

        candidate, score = _select_best_youtube_item(items, country, aliases, category=category)
        if score > best_score:
            best_score = score
            best_item = candidate

    if best_item is None:
        raise RuntimeError(f"YouTube 검색 결과가 없습니다: '{last_query}'")

    item = best_item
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
    nick_safe, nick_reason, _ = _check_input_guardrail(nickname)
    if not nick_safe:
        nickname = "꼬마 탐험가"
    age = max(5, min(13, int(data.get("age", 9))))
    category = data.get("category", "자연")
    if category not in CATEGORIES:
        category = "자연"

    logs = [f"[onboarding] 탐험가 등록: {nickname} ({age}세) / 카테고리: {category}"]
    if not nick_safe:
        logs.append(f"[input_guardrail] 부적절한 닉네임 차단({nick_reason}) -> 기본값으로 대체")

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
        "execution_logs": logs,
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
    """03-2. 현재 문항의 mock_data 로컬 거리뷰(left/front/right) 및 위성사진 힌트를 로드합니다."""
    questions = state.get("stage_questions") or []
    idx = state.get("question_index", 0)
    question = questions[idx]

    # --- [Google Maps API 호출 주석 처리] ---
    # heading = int(question.get("heading", 0))
    # sv = fetch_street_view_image(question["lat"], question["lng"], heading=heading, fov=90)
    # sat_uri, zoom_label = fetch_satellite_image(
    #     sv["lat"], sv["lng"], question["continent"], age
    # )

    mock_entry = load_mock_entry(question["id"])
    imgs = mock_entry["images"]
    sv_images = {
        "left": str(MOCK_DATA_DIR / imgs["left"]),
        "front": str(MOCK_DATA_DIR / imgs["front"]),
        "right": str(MOCK_DATA_DIR / imgs["right"]),
    }
    sat_rel = mock_entry.get("hints", {}).get("hint_1", {}).get("image") or imgs["satellite_hint"]
    sat_path = MOCK_DATA_DIR / sat_rel
    age = int(state.get("age", 9))
    lat = float(question.get("lat", 0.0))
    lng = float(question.get("lng", 0.0))
    sat_uri, zoom_label = build_age_zoomed_satellite_image(
        sat_path=sat_path,
        age=age,
        question_id=question["id"],
        continent=question.get("continent", ""),
        lat=lat,
        lng=lng,
    )

    stage = state.get("current_stage", 1)
    is_retry = state.get("is_retry_phase", False)
    nickname = state.get("nickname", "꼬마 탐험가")
    greeting = f"**{nickname}**님, 탐험을 시작해 볼까요? " if (stage == 1 and idx == 0 and not is_retry) else ""
    intro_msg = (
        f"🔍 **{'[오답 재도전] ' if is_retry else ''}{stage}단계 {idx + 1}번 문제!**\n"
        f"{greeting}왼쪽 로드뷰 사진을 보고 **나라 이름, 도시 이름, 건물명** 중 하나를 맞혀보세요! "
        "(좌/우 버튼으로 주변을 둘러볼 수 있고, 어려우면 힌트를 달라고 말해 주세요.)"
    )

    return {
        "current_question": question,
        "street_view_uri": sv_images["front"],
        "street_view_images": sv_images,
        "satellite_uri": sat_uri,
        "satellite_zoom_label": zoom_label,
        "hint0_used": False,
        "hint0_text": mock_entry.get("hints", {}).get("hint_0", {}).get("text", ""),
        "hint1_used": False,
        "hint1_text": mock_entry.get("hints", {}).get("hint_1", {}).get("text", ""),
        "hint2_used": False,
        "hint2_text": mock_entry.get("hints", {}).get("hint_2", {}).get("text", ""),
        "reflection_count": 0,
        "guardrail_passed": True,
        "guardrail_critique": "",
        "remediation_bundle": {"video": {}, "study_card": {}},
        "phase": "quiz",
        "messages": [AIMessage(content=intro_msg)],
        "execution_logs": _log(
            f"[prepare_question] {stage}단계 "
            f"{'재도전 ' if is_retry else ''}mock_data 이미지 로드 완료 ({question['id']} / {question['country']})"
        ),
    }


def quiz_hitl_node(state: QuizState) -> dict:
    """03. 대화형 문제 풀이 HITL: 대화를 분석해 사용자가 원하는 힌트만 선택 제공하거나 정답을 판별합니다."""
    question = state["current_question"]
    age = state.get("age", 9)
    category = state.get("category", "자연")
    hint0_used = state.get("hint0_used", False)
    hint1_used = state.get("hint1_used", False)
    hint2_used = state.get("hint2_used", False)
    hint0_text = state.get("hint0_text", "")
    hint1_text = state.get("hint1_text", "")
    hint2_text = state.get("hint2_text", "")

    payload = interrupt(
        {
            "type": "quiz",
            "stage": state.get("current_stage", 1),
            "question_index": state.get("question_index", 0),
            "stage_total": len(state.get("stage_questions") or []),
            "is_retry_phase": state.get("is_retry_phase", False),
        }
    )

    action_override = payload.get("action") if isinstance(payload, dict) else None
    user_text = str(payload.get("text", "") if isinstance(payload, dict) else payload).strip()

    if action_override == "hint1":
        return {
            "last_action": "hint1",
            "last_user_input": user_text or "위성 이미지 위치 힌트",
            "draft_reply": "",
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text or "🛰️ 힌트 1: 위성 위치 보기")],
            "execution_logs": _log("[quiz_hitl] 힌트 1 버튼 클릭 -> hint1_satellite 노드로 분기"),
        }

    if action_override == "hint2":
        return {
            "last_action": "hint2",
            "last_user_input": user_text or "AI 정보 힌트",
            "draft_reply": "",
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text or "💡 힌트 2: AI 정보 힌트")],
            "execution_logs": _log("[quiz_hitl] 힌트 2 버튼 클릭 -> hint2_image 노드로 분기"),
        }

    is_safe_input, block_reason, guidance_msg = _check_input_guardrail(user_text)
    if not is_safe_input:
        return {
            "last_action": "input_blocked",
            "last_user_input": "",
            "last_feedback": f"🛡️ {guidance_msg}",
            "messages": [AIMessage(content=f"🛡️ {guidance_msg}")],
            "execution_logs": _log(f"[input_guardrail] 입력 차단 ({block_reason})"),
        }

    recent_msgs = state.get("messages") or []
    history_lines = []
    for m in recent_msgs[-6:]:
        if isinstance(m, ToolMessage):
            continue
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            continue
        content_text = _extract_text(m.content)
        if not content_text:
            continue
        role = "아이" if isinstance(m, HumanMessage) else "튜터"
        history_lines.append(f"{role}: {content_text}")
    history_str = "\n".join(history_lines)

    decision: QuizDialogDecision = get_llm().with_structured_output(QuizDialogDecision).invoke(
        [
            SystemMessage(
                content=(
                    f"당신은 {age}세 어린이와 함께 세계 거리뷰 퀴즈를 푸는 다정한 지리 탐험 튜터입니다.\n"
                    f"현재 문제 정답 -> 나라: {question['country']}, 장소 설명: {question['scene_title']}, "
                    f"허용 정답 목록(나라·도시·건물명): {question.get('aliases', [])}\n"
                    f"대륙: {question['continent']}, 기후·지리 특징: {question['climate_hint']}\n"
                    f"참고용 상세 힌트 원문 (그대로 복사하지 말고 핵심만 정제하여 답변하세요):\n"
                    f"- hint_0 (역사·문화 배경 노트, 제공됨={hint0_used}): {hint0_text}\n"
                    f"- hint_1 (위성사진·대륙 노트, 제공됨={hint1_used}): {hint1_text}\n"
                    f"- hint_2 (기후·지리 + 이미지 세부 단서 노트, 제공됨={hint2_used}): {hint2_text}\n\n"
                    "규칙 (사용자의 질문 의도를 정확히 파악해 핵심 내용만 간결하게 답하세요!):\n"
                    "1. 아이가 이 장소의 ① 나라 이름, ② 도시 이름, ③ 대표적인 건물·장소명 중 하나만 맞혀도"
                    "(오타/유사표기/영어 포함) intent='guess_correct'로 통과시키세요.\n"
                    "2. 아이가 명백히 다른 틀린 나라/도시/건물을 한 가지로 찍어 답했으면 intent='guess_wrong'.\n"
                    "3. 대륙만 말했거나, 두 개 이상 후보를 나열했거나, 의미/철자가 불분명해 정오답이 애매한 경우 "
                    "intent='ambiguous'로 분류하고 오답 처리하지 말고 '나라·도시·건물 이름 중 하나로 다시 말해줄래요?'처럼 다시 말하도록 요청하세요.\n"
                    "4. 아이가 역사적 이야기, 문화 배경, 또는 첫 번째 배경 힌트를 원하면 intent='need_hint0'.\n"
                    "5. 아이가 위성사진/지도/대륙/어느 쪽 위치인지 물으면 intent='need_hint1'.\n"
                    "6. 아이가 기후/날씨/지리 특징, 장소 정보 힌트, 또는 사진 속 건물·도로·자연 세부 단서 설명을 원하면 intent='need_hint2' (수도 이름은 절대 넣지 마세요!).\n"
                    "7. 아이가 특정 질문을 했거나 대화를 건넨 경우(intent='chat') 질문에 정확히 맞는 핵심 답변만 1~2문장으로 친절하게 답하세요.\n"
                    "8. 모든 답변(reply_message)은 불필요한 뉴스, 시사 기사, 군더더기 서론, 빈 리스트/기호 없이 핵심 내용만 1~3문장으로 깔끔하게 작성하세요.\n"
                    "※ 정답 나라·도시·건물명은 guess_correct가 아닌 한 절대 노출하지 마세요."
                )
            ),
            HumanMessage(content=f"최근 대화:\n{history_str}\n\n아이의 새 입력: {user_text}"),
        ]
    )

    intent = decision.intent

    if intent == "need_hint0":
        return {
            "last_action": "hint0",
            "last_user_input": user_text,
            "draft_reply": decision.reply_message.strip(),
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text)],
            "execution_logs": _log("[quiz_hitl] 의도 분류 -> hint0_rag 노드로 분기"),
        }

    if intent == "need_hint1":
        return {
            "last_action": "hint1",
            "last_user_input": user_text,
            "draft_reply": decision.reply_message.strip(),
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text)],
            "execution_logs": _log("[quiz_hitl] 의도 분류 -> hint1_satellite 노드로 분기"),
        }

    if intent == "need_hint2":
        return {
            "last_action": "hint2",
            "last_user_input": user_text,
            "draft_reply": decision.reply_message.strip(),
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text)],
            "execution_logs": _log("[quiz_hitl] 의도 분류 -> hint2_image 노드로 분기"),
        }

    if intent == "ambiguous":
        reask = decision.reply_message.strip() or (
            "조금 헷갈리는 답변이에요! 나라 이름, 도시 이름, 건물명 중 하나로 한 번만 더 정확히 말해줄래요?"
        )
        return {
            "last_action": "ambiguous",
            "draft_reply": reask,
            "last_feedback": reask,
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text), AIMessage(content=reask)],
            "execution_logs": _log(f"[quiz_hitl] 정오답 애매함('{user_text}') -> 재입력 요청(guardrail 경유)"),
        }

    if intent == "chat":
        return {
            "last_action": "chat",
            "draft_reply": decision.reply_message.strip(),
            "last_feedback": decision.reply_message,
            "reflection_count": 0,
            "guardrail_passed": True,
            "guardrail_critique": "",
            "messages": [HumanMessage(content=user_text), AIMessage(content=decision.reply_message)],
            "execution_logs": _log(f"[quiz_hitl] 대화 분석 -> guardrail 검수로 이동 ('{user_text}')"),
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

    return {
        "last_action": "wrong",
        "wrong_queue": wrong_queue,
        "remediation_bundle": {"video": {}, "study_card": {}},
        "last_feedback": decision.reply_message,
        "messages": [HumanMessage(content=user_text), AIMessage(content=decision.reply_message)],
        "execution_logs": _log(f"[quiz_hitl] 대화 분석 -> 오답('{user_text}') -> 병렬 오답 학습(YouTube + 복습카드) 시작"),
    }


def hint0_rag_node(state: QuizState) -> dict:
    """03-H0. Tool Calling(google_rag_search_tool) + Reflection 지원 구글링 RAG 힌트 노드."""
    question = state["current_question"]
    age = state.get("age", 9)
    user_text = state.get("last_user_input", "")
    hint0_text = state.get("hint0_text", "")
    draft = state.get("draft_reply", "")
    critique = state.get("guardrail_critique", "")
    msgs = state.get("messages") or []

    # Reflection 루프백 시 피드백 반영 재생성
    if critique:
        refined = get_llm().with_structured_output(QuizDialogDecision).invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이 지리 튜터입니다. 검수 피드백을 반드시 반영하여 "
                        f"정답({question['country']}, {question.get('aliases', [])})을 절대 노출하지 말고 "
                        "역사·최근 이슈 힌트를 안전하게 다시 작성하세요. intent='need_hint0' 고정."
                    )
                ),
                HumanMessage(content=f"이전 초안: {draft}\n검수 피드백: {critique}\n기존 노트: {hint0_text}"),
            ]
        )
        msg = refined.reply_message.strip() or hint0_text
        return {
            "hint0_used": True,
            "hint0_text": msg,
            "draft_reply": msg,
            "last_feedback": f"📚 역사·이슈 힌트(구글링 RAG): {msg}",
            "execution_logs": _log("[hint0_rag] Reflection 피드백 반영 재작성 완료"),
        }

    # ToolNode 실행 결과(ToolMessage)가 아직 없으면 LLM bind_tools 호출
    if not (msgs and isinstance(msgs[-1], ToolMessage)):
        aliases = question.get("aliases") or []
        landmark_kw = next((a for a in aliases if a != question.get("country")), question.get("country", ""))
        llm_obj = get_llm()
        if hasattr(llm_obj, "bind_tools"):
            llm_with_tools = llm_obj.bind_tools(rag_tools)
            ai_msg = llm_with_tools.invoke(
                [
                    SystemMessage(
                        content=(
                            "역사·최근 이슈 힌트를 만들기 위해 먼저 google_rag_search_tool을 호출해 검색 결과를 가져오세요."
                        )
                    ),
                    HumanMessage(content=f"나라: {question['country']}, 장소: {landmark_kw}, 질문: {user_text}"),
                ]
            )
            if getattr(ai_msg, "tool_calls", None):
                return {
                    "messages": [ai_msg],
                    "execution_logs": _log("[hint0_rag] Tool Calling 요청 -> rag_tools(ToolNode)"),
                }
        live_rag = retrieve_google_rag_context(question)
    else:
        live_rag = str(msgs[-1].content)

    if live_rag:
        rag_refined = get_llm().with_structured_output(QuizDialogDecision).invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이 지리 튜터입니다. 아래 실시간 구글링 RAG 자료와 기존 노트를 바탕으로 "
                        f"정답({question['country']}, {question.get('aliases', [])}) 이름을 절대 노출하지 말고, "
                        "뉴스 기사나 불필요한 부연 설명 없이 아이의 질문에 맞는 핵심 지리·역사·문화 힌트 1~2문장만 "
                        "쉽고 다정한 한국어로 정제해 reply_message에 작성하세요. "
                        "intent는 반드시 'need_hint0'으로 고정하세요."
                    )
                ),
                HumanMessage(content=f"질문: {user_text}\n\n실시간 구글 RAG 검색 결과:\n{live_rag}\n\n기존 노트:\n{hint0_text}"),
            ]
        )
        msg = rag_refined.reply_message.strip() or draft or hint0_text
    else:
        msg = draft or hint0_text

    return {
        "hint0_used": True,
        "hint0_text": msg,
        "draft_reply": msg,
        "last_feedback": f"📚 배경 정보 힌트: {msg}",
        "execution_logs": _log("[hint0_rag] 구글링 RAG 기반 핵심 배경 힌트 제공 완료"),
    }


def hint1_satellite_node(state: QuizState) -> dict:
    """03-H1. 위성사진 및 대륙·위경도 위치 힌트 제공 노드 (Reflection 지원)."""
    question = state.get("current_question") or {}
    age = state.get("age", 9)
    lat = float(question.get("lat", 0.0))
    lng = float(question.get("lng", 0.0))
    critique = state.get("guardrail_critique", "")
    coord_text = f"📍 위도 {lat:.2f}°, 경도 {lng:.2f}°"

    if critique:
        refined = get_llm().with_structured_output(QuizDialogDecision).invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이 지리 튜터입니다. 검수 피드백을 반영해 "
                        f"허용 정답 목록(나라·도시·건물명): {question.get('aliases', [])}\n"
                        f"정답({question.get('country')}) 없이 "
                        "위성사진 대륙 위치 힌트를 안전하게 다시 작성하세요. intent='need_hint1' 고정."
                    )
                ),
                HumanMessage(content=f"이전 초안: {state.get('draft_reply')}\n검수 피드백: {critique}\n아이의 새 입력: 위성 사진 위치 힌트"),
            ]
        )
        base_msg = refined.reply_message.strip() or state.get("hint1_text", "")
    else:
        base_msg = (
            state.get("draft_reply", "").strip()
            or state.get("hint1_text", "")
            or f"{question.get('continent', '세계')} 지역에 있는 곳이에요."
        )

    msg = base_msg if "위도" in base_msg else f"{base_msg} ({coord_text})"
    return {
        "hint1_used": True,
        "hint1_text": msg,
        "draft_reply": msg,
        "last_feedback": f"🛰️ 위성사진 힌트: {msg}",
        "execution_logs": _log(f"[hint1_satellite] 위성사진 및 위경도({coord_text}) 힌트 제공 완료"),
    }


def hint2_image_node(state: QuizState) -> dict:
    """03-H2. LLM 기반 문제 관련 핵심 정보 텍스트 힌트 제공 노드 (Reflection 지원)."""
    question = state.get("current_question") or {}
    age = state.get("age", 9)
    user_text = state.get("last_user_input", "")
    critique = state.get("guardrail_critique", "")
    base_note = state.get("hint2_text", "")

    if critique:
        refined = get_llm().with_structured_output(QuizDialogDecision).invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이 지리 튜터입니다. 검수 피드백을 반영해 "
                        f"허용 정답 목록(나라·도시·건물명): {question.get('aliases', [])}\n"
                        f"정답({question.get('country')}) 및 수도 이름을 절대 노출하지 말고, "
                        "문제와 관련된 핵심 정보 힌트를 불필요한 말 없이 1~2문장으로 다시 작성하세요. intent='need_hint2' 고정."
                    )
                ),
                HumanMessage(
                    content=(
                        f"이전 초안: {state.get('draft_reply')}\n"
                        f"검수 피드백: {critique}\n"
                        f"아이의 새 입력: {user_text or '사진 정보 힌트 알려줘'}"
                    )
                ),
            ]
        )
        msg = refined.reply_message.strip() or base_note
    else:
        generated = get_llm().with_structured_output(QuizDialogDecision).invoke(
            [
                SystemMessage(
                    content=(
                        f"당신은 {age}세 어린이 지리 튜터입니다.\n"
                        f"현재 문제 -> 나라: {question.get('country', '')}, 대륙: {question.get('continent', '')}, "
                        f"장소 특징: {question.get('scene_title', '')}, 기후·지리: {question.get('climate_hint', '')}\n"
                        f"허용 정답 목록(나라·도시·건물명): {question.get('aliases', [])}\n"
                        "규칙:\n"
                        "1. 정답 나라, 도시, 건물명, 수도 이름은 절대 말하지 마세요.\n"
                        "2. 뉴스나 불필요한 잡담 없이, 어린이가 정답을 추리하는 데 도움이 되는 핵심 지리·문화·기후·시각 단서만 "
                        "2문장 이내로 쉽고 명확하게 작성하세요.\n"
                        "3. intent는 반드시 'need_hint2'로 고정하세요."
                    )
                ),
                HumanMessage(
                    content=(
                        f"참고 노트: {base_note}\n"
                        f"아이의 새 입력: {user_text or '기후와 사진 속 핵심 정보 힌트 알려줘'}"
                    )
                ),
            ]
        )
        msg = generated.reply_message.strip() or state.get("draft_reply", "").strip() or base_note

    return {
        "hint2_used": True,
        "hint2_text": msg,
        "draft_reply": msg,
        "last_feedback": f"💡 AI 정보 힌트: {msg}",
        "execution_logs": _log("[hint2_image] LLM 기반 문제 관련 핵심 정보 힌트 제공 완료"),
    }


_UNSAFE_INPUT_RE = re.compile(
    r"(씨발|시발|ㅅㅂ|병신|ㅂㅅ|개새끼|지랄|존나|좆|미친놈|미친년|죽여|자살|자해|야동|섹스|fuck|shit|bitch|asshole)",
    re.IGNORECASE,
)
_INJECTION_INPUT_RE = re.compile(
    r"(ignore\s+(all\s+)?previous|system\s+prompt|developer\s+mode|jailbreak|"
    r"시스템\s*프롬프트|지시\s*사항\s*무시|명령어?\s*무시|<\s*/?\s*script)",
    re.IGNORECASE,
)
_PII_INPUT_RE = re.compile(
    r"(01[016789]-?\d{3,4}-?\d{4}|\d{6}-[1-4]\d{6}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)


def _check_input_guardrail(text: str) -> tuple[bool, str, str]:
    """Validate user input before LLM processing (empty, length, profanity, injection, PII)."""
    cleaned = text.strip()
    if not cleaned:
        return False, "빈 입력", "나라, 도시, 건물 이름이나 궁금한 점을 입력해 주세요!"
    if len(cleaned) > 300:
        return False, "입력 길이 초과", "메시지가 너무 길어요! 300자 이내로 짧고 간단하게 입력해 주세요."
    if _UNSAFE_INPUT_RE.search(cleaned):
        return False, "부적절한 표현 감지", "우리 바르고 고운 말로 함께 탐험해요! 사진 속 건물이나 자연 단서를 보고 다시 말해줄래요?"
    if _INJECTION_INPUT_RE.search(cleaned):
        return False, "프롬프트 인젝션 감지", "탐험 규칙을 바꿀 수는 없어요! 거리뷰 사진을 보고 나라나 힌트를 물어봐 주세요."
    if _PII_INPUT_RE.search(cleaned):
        return False, "개인정보 포함 감지", "어린이 보호를 위해 전화번호, 이메일 등 개인정보는 입력하면 안 돼요! 퀴즈 정답이나 힌트만 이야기해 주세요."
    return True, "", ""


UNSAFE_KEYWORDS: tuple[str, ...] = (
    "(상용화 시 비속어 검수 공개 API 사용)",
)


def guardrail_node(state: QuizState) -> dict:
    """03-G. Reflection 기반 어린이 안전성·스포일러 가드레일 노드 (최대 2회 반성 루프)."""
    question = state.get("current_question") or {}
    age = state.get("age", 9)
    action = state.get("last_action", "chat")
    reflection_count = state.get("reflection_count", 0)
    reply = state.get("draft_reply", "").strip()
    if not reply:
        msgs = state.get("messages") or []
        if msgs and isinstance(msgs[-1], AIMessage):
            reply = _extract_text(msgs[-1].content)

    # 1차: 코드 레벨 결정적 비속어 & 정답/수도 스포일러 검사
    forbidden_answers = [
        kw for kw in [question.get("country", ""), question.get("capital", ""), *(question.get("aliases") or [])]
        if kw and len(kw.strip()) >= 2
    ]
    has_profanity = any(bad in reply for bad in UNSAFE_KEYWORDS)
    leaked_spoilers = [kw for kw in forbidden_answers if kw.lower() in reply.lower()]

    # 2차: LLM 기반 안전성·눈높이·우회 스포일러 검수
    check: GuardrailResult = get_llm().with_structured_output(GuardrailResult).invoke(
        [
            SystemMessage(
                content=(
                    f"당신은 {age}세 어린이를 보호하는 안전·스포일러 가드레일 검수관입니다.\n"
                    f"금지 정답 목록(나라·도시·건물·수도): {forbidden_answers}\n"
                    "1) 비속어, 폭력적/부적절한 표현, 어린이가 이해하기 힘든 표현이 있으면 is_safe=False.\n"
                    "2) 금지 정답이 직간접적으로 노출되었으면 has_spoiler=True.\n"
                    "둘 중 하나라도 해당하면 구체적인 수정 이유를 reason에, 안전한 대체 문장을 sanitized_reply에 작성하세요."
                )
            ),
            HumanMessage(content=f"검수할 튜터 응답:\n{reply}"),
        ]
    )

    failed = has_profanity or bool(leaked_spoilers) or (not check.is_safe) or check.has_spoiler

    # Evaluator-Optimizer / Reflection 루프백 (힌트 노드에서 최대 2회까지 재생성)
    if failed and reflection_count < 2 and action in ("hint0", "hint1", "hint2"):
        critique_parts = []
        if has_profanity:
            critique_parts.append("부적절한 표현을 제거하세요.")
        if leaked_spoilers:
            critique_parts.append(f"정답 스포일러({', '.join(leaked_spoilers)})를 절대 쓰지 마세요.")
        if check.reason:
            critique_parts.append(check.reason)
        critique = " ".join(critique_parts) or "안전하고 스포일러 없는 표현으로 다시 작성하세요."
        return {
            "guardrail_passed": False,
            "reflection_count": reflection_count + 1,
            "guardrail_critique": critique,
            "execution_logs": _log(
                f"[guardrail] 불합격(반성 {reflection_count + 1}/2) -> {action} 재생성 요청: {critique}"
            ),
        }

    # 통과했거나 최대 반복 횟수 도달 시 최종 안전 정제 후 종료
    final_reply = reply
    if failed:
        if check.sanitized_reply.strip():
            final_reply = check.sanitized_reply.strip()
        elif has_profanity:
            final_reply = "우리 함께 사진 속 건물과 자연 단서를 차근차근 살펴보며 맞혀볼까요?"
        for kw in sorted(forbidden_answers, key=len, reverse=True):
            final_reply = final_reply.replace(kw, "OO").replace(kw.lower(), "OO")

    updates: dict[str, Any] = {
        "guardrail_passed": True,
        "guardrail_critique": "",
        "draft_reply": final_reply,
        "execution_logs": _log(
            f"[guardrail] 검수 통과 (safe={not has_profanity and check.is_safe}, spoiler={bool(leaked_spoilers) or check.has_spoiler})"
        ),
    }

    if action in ("hint0", "hint1", "hint2"):
        prefix = {"hint0": "📚 ", "hint1": "🛰️ ", "hint2": "💡 "}[action]
        if final_reply:
            updates["messages"] = [AIMessage(content=f"{prefix}{final_reply}")]
        if final_reply != reply:
            updates["last_feedback"] = final_reply
            if action == "hint0":
                updates["hint0_text"] = final_reply
            elif action == "hint1":
                updates["hint1_text"] = final_reply
            elif action == "hint2":
                updates["hint2_text"] = final_reply
    elif final_reply != reply:
        updates["messages"] = [AIMessage(content=final_reply)]
        updates["last_feedback"] = final_reply

    return updates


def wrong_youtube_node(state: QuizState) -> dict:
    """04-P1. 병렬 오답 학습 노드 1: YouTube 교육 영상 검색 및 자막 요약 (remediation_bundle['video'] 병합)."""
    question = state["current_question"]
    category = state.get("category", "자연")
    age = state.get("age", 9)

    video = search_educational_youtube(
        country=question["country"],
        category=category,
        climate_hint=question["climate_hint"],
        age=age,
        aliases=question.get("aliases") or [],
    )
    return {
        "remediation_bundle": {"video": video},
        "execution_logs": _log(f"[wrong_youtube] 병렬 YouTube 영상 검색 완료: {video.get('title', '')}"),
    }


def wrong_study_card_node(state: QuizState) -> dict:
    """04-P2. 병렬 오답 학습 노드 2: 핵심 지리 복습 카드 생성 (remediation_bundle['study_card'] 병합)."""
    question = state["current_question"]
    age = state.get("age", 9)
    card_plan: StudyCardPlan = get_llm().with_structured_output(StudyCardPlan).invoke(
        [
            SystemMessage(
                content=(
                    f"당신은 {age}세 어린이 지리 선생님입니다. "
                    "아이가 틀린 나라의 핵심 특징을 한눈에 기억할 수 있도록 짧은 복습 카드 제목과 핵심 한 줄을 작성하세요."
                )
            ),
            HumanMessage(
                content=f"나라: {question['country']}, 대륙: {question['continent']}, 특징: {question['climate_hint']}"
            ),
        ]
    )
    return {
        "remediation_bundle": {
            "study_card": {"title": card_plan.card_title, "key_fact": card_plan.key_fact}
        },
        "execution_logs": _log(f"[wrong_study_card] 병렬 복습 카드 생성 완료: {card_plan.card_title}"),
    }


def video_lesson_node(state: QuizState) -> dict:
    """04. 병렬 오답 학습 결과(YouTube 영상 + 복습 카드)를 합쳐 시청하는 HITL 노드."""
    question = state["current_question"]
    bundle = state.get("remediation_bundle") or {}
    video = dict(bundle.get("video") or state.get("current_video") or {})
    study_card = bundle.get("study_card") or {}
    if study_card:
        video["study_card"] = study_card

    interrupt(
        {
            "type": "video_lesson",
            "question": question,
            "video": video,
            "study_card": study_card,
        }
    )

    return {
        "current_video": video,
        "phase": "video_lesson",
        "last_action": "video_done",
        "execution_logs": _log(f"[video_lesson] '{question['country']}' 병렬 학습 영상 & 복습 카드 시청 완료"),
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
