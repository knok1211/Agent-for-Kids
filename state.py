"""Shared LangGraph state schema and Pydantic structured output models."""

import operator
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
    street_view_images: dict    # {"left": str, "front": str, "right": str}
    satellite_uri: str
    satellite_zoom_label: str
    hint0_used: bool            # 맨 처음 힌트: 구글링 RAG 기반 역사·최근 이슈 힌트
    hint0_text: str             # hint_0 텍스트
    hint1_used: bool            # 힌트 1: 시각적 힌트 (위성사진)
    hint1_text: str             # 힌트 1 설명
    hint2_used: bool            # 힌트 2: 통합 텍스트 힌트 (기후·지리 특징 + 이미지 세부 단서)
    hint2_text: str             # 힌트 2 설명

    # 03-G. Reflection / Guardrail 루프 제어
    reflection_count: int
    guardrail_passed: bool
    guardrail_critique: str

    # 04. 병렬 오답 학습(Parallelization + operator.or_ Reducer) & 완료 흐름
    remediation_bundle: Annotated[dict, operator.or_]
    phase: Literal["onboarding", "quiz", "video_lesson", "completed"]
    last_action: str
    last_user_input: str
    draft_reply: str
    last_feedback: str
    current_video: dict         # YouTube API 검색 결과 + LLM 학습 요약
    execution_logs: Annotated[list[str], add_or_reset]


# --- Structured Output Schemas (Pydantic) ---


class QuizDialogDecision(BaseModel):
    """LLM analysis of the child's conversational input during a quiz question."""

    intent: Literal["guess_correct", "guess_wrong", "ambiguous", "need_hint0", "need_hint1", "need_hint2", "chat"] = Field(
        description=(
            "Classified intent based strictly on what the child asked for: "
            "'guess_correct' if the child clearly named the correct country, city, OR landmark/building name; "
            "'guess_wrong' if the child clearly and unambiguously guessed a single different wrong place; "
            "'ambiguous' if the guess is vague or ambiguous (e.g., continent only, multiple candidates, unclear typo/hesitation) so we should ask the child to say it more clearly; "
            "'need_hint0' if the child asks for historical facts, cultural story, recent news/issues, or a general first background hint; "
            "'need_hint1' if the child specifically asks for a satellite map, continent, or location hint; "
            "'need_hint2' if the child specifically asks for climate, weather, or visual image details (buildings/roads/signs/nature); "
            "'chat' for general questions or encouragement without guessing."
        )
    )
    reply_message: str = Field(
        description=(
            "Warm, age-appropriate Korean response. Never reveal the answer unless intent is 'guess_correct'. "
            "Never mention the capital city in hints. Provide ONLY the hint type the user requested."
        )
    )


class VideoSelectionPlan(BaseModel):
    """LLM vetting result picking the most relevant, kid-safe YouTube video from candidates."""

    selected_index: int = Field(
        description="0-based index of the best candidate video, or -1 if none are suitable."
    )
    reason: str = Field(default="", description="Short Korean reason for the selection or rejection.")


class VideoSummaryPlan(BaseModel):
    """LLM-generated study summary connecting the YouTube video to the country's geography."""

    study_points: list[str] = Field(
        min_length=2,
        max_length=3,
        description="2-3 easy-to-remember bullet points for the child.",
    )


class StudyCardPlan(BaseModel):
    """LLM-generated concise geography review card for parallel wrong-answer remediation."""

    card_title: str = Field(description="Catchy Korean title for the review card.")
    key_fact: str = Field(description="One easy-to-remember geographic/cultural takeaway for the child.")


class GuardrailResult(BaseModel):
    """LLM safety, age-appropriateness, and spoiler check result for tutor replies."""

    is_safe: bool = Field(description="True if free of profanity, harmful/inappropriate content, and age-appropriate.")
    has_spoiler: bool = Field(description="True if the target country, city, landmark, or capital is leaked.")
    sanitized_reply: str = Field(description="Safe, spoiler-free Korean reply if either check failed; otherwise empty.")
    reason: str = Field(default="", description="Short reason for the guardrail decision.")
