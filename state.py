"""Shared LangGraph state schema and Pydantic structured output models."""

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import AnyMessage, add_messages
from pydantic import BaseModel, Field

CATEGORIES: list[str] = ["건물", "교통시설", "자연"]


def add_or_reset(left: list | None, right: list | None) -> list:
    """Append items to a list, or reset to [] when None is passed."""
    if right is None:
        return []
    return (left or []) + right


class QuizState(TypedDict):
    """Central shared state across all LangGraph nodes for the 3-stage country quiz."""

    messages: Annotated[list[AnyMessage], add_messages]

    # 01. 사용자 프로필
    nickname: str
    age: int                    # 5 ~ 13세
    category: str               # 건물, 교통시설, 자연
    completed_categories: list[str]

    # 03. 단계별 문제 진행 (3단계 x 3문항 = 총 9문항)
    current_stage: int          # 1, 2, 3
    stage_questions: list[dict] # 현재 단계의 3문항 (또는 재도전 큐)
    used_countries: list[str]   # 중복 출제 방지를 위한 출제 완료 나라 목록
    question_index: int         # 현재 문항 인덱스
    wrong_queue: list[dict]     # 현재 단계에서 오답 처리된 문항 목록 (단계 종료 후 재도전)
    is_retry_phase: bool        # 오답 재도전 중 여부
    total_solved: int           # 현재 카테고리 내 정답 완료 수 (0~9)

    # 현재 문항 & 2가지 힌트 상태
    current_question: dict
    street_view_uri: str
    street_view_lat: float
    street_view_lng: float
    street_view_heading: int
    satellite_uri: str
    satellite_zoom_label: str
    hint1_used: bool            # 힌트 1: 시각적 힌트 (위성사진)
    hint1_text: str             # 힌트 1 LLM 설명
    hint2_used: bool            # 힌트 2: 텍스트 힌트 (수도 + 기후/특징)
    hint2_text: str             # 힌트 2 LLM 설명

    # 04 & 05. 오답 영상 학습 & 완료 흐름
    phase: Literal["onboarding", "quiz", "video_lesson", "completed"]
    last_action: str
    last_feedback: str
    current_video: dict         # YouTube API 검색 결과 + LLM 학습 요약
    execution_logs: Annotated[list[str], add_or_reset]


# --- Structured Output Schemas (Pydantic) ---


class GeneratedQuestion(BaseModel):
    """Single dynamically generated country quiz question."""

    country: str = Field(description="Correct country name in Korean (e.g., 대한민국, 프랑스, 브라질).")
    aliases: list[str] = Field(description="Accepted Korean/English country name variants.")
    capital: str = Field(description="Capital city of the country in Korean.")
    continent: str = Field(description="Continent name in Korean (아시아, 유럽, 아프리카, 북아메리카, 남아메리카, 오세아니아).")
    lat: float = Field(description="Latitude of an iconic outdoor Street View location matching the category.")
    lng: float = Field(description="Longitude of an iconic outdoor Street View location matching the category.")
    scene_title: str = Field(description="Short spoiler-free description of the street view scene.")
    climate_hint: str = Field(description="Kid-friendly geographic/climate clue without revealing the country name.")


class StageQuestionsPlan(BaseModel):
    """Three country quiz questions generated for one stage."""

    questions: list[GeneratedQuestion] = Field(
        min_length=3,
        max_length=3,
        description="Exactly 3 distinct country questions for the requested category and stage.",
    )


class QuizDialogDecision(BaseModel):
    """LLM analysis of the child's conversational input during a quiz question."""

    intent: Literal["guess_correct", "guess_wrong", "need_hint1", "need_hint2", "chat"] = Field(
        description=(
            "Classified intent: "
            "'guess_correct' if the child named the correct country; "
            "'guess_wrong' if the child explicitly guessed a different wrong country; "
            "'need_hint1' if the child asks for a hint/map/continent/help and hint1 is not used yet; "
            "'need_hint2' if the child asks for another hint/capital/climate or hint1 is already used; "
            "'chat' for general questions or encouragement without guessing a country."
        )
    )
    reply_message: str = Field(
        description=(
            "Warm, age-appropriate Korean response. Never reveal the target country name unless intent is 'guess_correct'. "
            "When intent is 'need_hint2', include the capital city and climate/geographic clue."
        )
    )


class VideoSummaryPlan(BaseModel):
    """LLM-generated study summary connecting the YouTube video to the country's geography."""

    study_points: list[str] = Field(
        min_length=2,
        max_length=3,
        description="2-3 easy-to-remember bullet points for the child.",
    )
