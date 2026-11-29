"""Shared state schema and structured output models for GeoQuiz Detective Agent."""

import operator
from typing import Annotated, Literal, Optional, TypedDict

from langgraph.graph.message import AnyMessage, add_messages
from pydantic import BaseModel, Field


def add_or_reset(left: list | None, right: list | None) -> list:
    """Append items to a list, or reset to [] when None is passed."""
    if right is None:
        return []
    return (left or []) + right


class VisualClues(TypedDict, total=False):
    """Parallel visual analysis clues extracted from Google Street View."""

    sign_and_text: str          # 간판, 표지판 언어 및 문구 (스포일러 제외)
    spoiler_keywords: list[str] # 출제 시 절대 노출 금지할 정답 지명 리스트
    architecture: str           # 건물 양식, 지붕, 도로 및 교통 특징
    nature_and_climate: str     # 식생(가로수), 지형, 날씨 단서


class LearningRecord(TypedDict):
    """Completed round record for cross-episode progression."""

    place_name: str
    geo_concept: str            # 학습한 지리 개념 (예: "현무암 돌담", "지중해성 기후")
    is_solved: bool
    attempts_used: int


class DetectiveState(TypedDict):
    """Central shared state across all LangGraph nodes and sub-agents."""

    # 대화 및 HITL 흐름 관리
    messages: Annotated[list[AnyMessage], add_messages]

    # 1. 탐정 프로필 및 누적 학습 상태 (Cross-Episode)
    age: int
    interest: str               # 예: "공룡", "기차", "바다", "성"
    is_first_visit: bool        # 첫 방문 여부 (연습 탐험 분기용)
    learning_history: Annotated[list[LearningRecord], operator.add]
    weak_themes: list[str]      # 취약 지리 테마 목록
    knowledge_cards: Annotated[list[str], operator.add] # 수집된 지식 도감 카드

    # 2. 난이도 추론 결과 (Difficulty Reasoning Output)
    difficulty_level: Literal["easy", "medium", "hard"]
    target_fov: int             # 카메라 시야각 (쉬움: 100, 보통: 80, 어려움: 60)
    hint_strategy: str          # 현재 턴의 힌트/출제 가이드라인

    # 3. 현재 사건(장소) 및 카메라 상태
    target_place: dict          # {"name": str, "lat": float, "lng": float, "country": str, "geo_concept": str}
    heading: int                # 현재 카메라 방위각 (0~360)
    current_image_url: str      # 현재 렌더링된 Google Street View 이미지 URL

    # 4. 병렬 시각 분석 결과
    visual_clues: Annotated[VisualClues, operator.or_]

    # 5. 수퍼바이저 & 안전 검수 (Reflection Loop)
    draft_message: str          # 스토리텔러가 작성한 퀴즈/힌트 초안
    critique_history: Annotated[list[str], add_or_reset] # 검수관 피드백 누적 (Reflexion)
    is_safe_and_valid: bool     # 검수 통과 여부
    reflection_count: int       # 무한 루프 방지용 카운터 (최대 3회)

    # 6. 추리 진행 및 결과
    attempt_count: int          # 현재 문제 오답 횟수 (최대 3회)
    hints_given: Annotated[list[str], add_or_reset] # 중복 방지를 위한 제공된 힌트 기록
    user_action: Literal["guess", "move_camera", "skip_problem", "next_round", "quit"]
    last_user_input: str
    recommended_video: Optional[dict] # 실패 시 추천된 유튜브 영상 및 단서 매칭 해설

    # 7. UI/디버깅용 실행 로그
    execution_logs: Annotated[list[str], add_or_reset]


# --- Structured Output Schemas (Pydantic) ---


class DifficultyPlan(BaseModel):
    """Structured output for the Difficulty & Learning Goal Reasoning Agent."""

    difficulty_level: Literal["easy", "medium", "hard"] = Field(
        description="Inferred difficulty level based on age, history, and recent attempts."
    )
    target_fov: int = Field(
        description="Camera field of view: 100 for easy, 80 for medium, 60 for hard."
    )
    selected_place_name: str = Field(
        description="Name of the dynamically generated real-world landmark or street location."
    )
    country: str = Field(
        description="Country where the selected place is located (in Korean)."
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Accepted answer keywords/aliases in Korean and English (city, landmark, country).",
    )
    lat: float = Field(
        description="Latitude of a real-world street-view accessible location."
    )
    lng: float = Field(
        description="Longitude of a real-world street-view accessible location."
    )
    geo_concept: str = Field(
        description="Core geography or cultural concept for the child to learn from this place."
    )
    hint_strategy: str = Field(
        description="Guideline for what clues and vocabulary level to use in this turn."
    )
    reasoning: str = Field(
        description="Brief explanation of why this difficulty, place, and strategy were chosen."
    )


class PracticePlacePlan(BaseModel):
    """Structured output for dynamically generating a tutorial practice place."""

    name: str = Field(description="Easy, famous landmark name for practice (e.g., 에펠탑 (파리)).")
    country: str = Field(description="Country name in Korean.")
    aliases: list[str] = Field(description="Accepted answer keywords for the practice question.")
    lat: float = Field(description="Latitude of the practice place.")
    lng: float = Field(description="Longitude of the practice place.")
    geo_concept: str = Field(description="Simple geography concept for the tutorial.")
    intro_clues: str = Field(description="Brief visual clue guide (signs, building, nature) without spoiling the name.")


class SignAnalysis(BaseModel):
    """Structured output for sign_analyzer_node."""

    sign_and_text: str = Field(description="Description of visible street signs, language, or text clues without spoilers.")
    spoiler_keywords: list[str] = Field(description="Exact place/country/landmark names that must never be leaked.")


class ArchitectureAnalysis(BaseModel):
    """Structured output for architecture_analyzer_node."""

    architecture: str = Field(description="Architectural style, roofs, roads, and cultural/transport clues.")


class NatureAnalysis(BaseModel):
    """Structured output for nature_analyzer_node."""

    nature_and_climate: str = Field(description="Vegetation, terrain, and climate clues.")


class GuardrailResult(BaseModel):
    """Structured output for the Safety, Spoiler & Age-appropriateness Reflector."""

    is_passed: bool = Field(
        description="True only if no spoiler keywords appear, vocabulary fits the child's age, and content is safe."
    )
    critique: str = Field(
        description="Specific actionable feedback if failed, or 'PASS' if approved."
    )


class UserIntent(BaseModel):
    """Structured output for classifying child detective input during guess HITL."""

    user_action: Literal["guess", "move_camera", "skip_problem", "next_round", "quit"] = Field(
        description="Classified intent of the user's message. Use 'skip_problem' when the child gives up or asks for another problem."
    )
    is_correct_guess: bool = Field(
        default=False,
        description="True if user_action is 'guess' and the answer matches the target place or country/landmark.",
    )
    camera_heading_delta: int = Field(
        default=0,
        description="Degrees to rotate camera heading (e.g., -90 for left, 90 for right, 180 for behind).",
    )
    camera_fov_delta: int = Field(
        default=0,
        description="FOV adjustment (e.g., -20 to zoom in, +20 to zoom out).",
    )
    reason: str = Field(
        default="",
        description="Short reason for the classification and answer judgment.",
    )
