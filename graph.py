"""LangGraph workflow definition for GeoQuiz Kids Street-View Detective Agent."""

import sqlite3
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import (
    architecture_analyzer_node,
    camera_navigator_node,
    difficulty_reasoning_node,
    guardrail_reflector_node,
    guess_hitl_node,
    intake_node,
    nature_analyzer_node,
    next_round_hitl_node,
    practice_node,
    reward_node,
    sign_analyzer_node,
    skip_problem_node,
    storyteller_node,
    street_view_tool_node,
    supervisor_node,
    video_remediation_node,
)
from state import DetectiveState


def route_check_history(state: DetectiveState) -> Literal["intake", "difficulty_reasoning"]:
    """첫 방문(또는 미등록) 여부에 따라 온보딩 또는 실전 탐험으로 분기합니다."""
    if not state.get("age") or state.get("is_first_visit", True):
        return "intake"
    return "difficulty_reasoning"


def route_after_guardrail(state: DetectiveState) -> Literal["supervisor", "guess_hitl"]:
    """검수 결과에 따라 수퍼바이저로 루프백하거나 추리 단계로 진행합니다."""
    if not state.get("is_safe_and_valid", False) and state.get("reflection_count", 0) < 3:
        return "supervisor"
    return "guess_hitl"


def route_after_guess(
    state: DetectiveState,
) -> Literal["camera_navigator", "skip_problem", "reward", "video_remediation", "difficulty_reasoning", "__end__"]:
    """사용자의 추리/카메라 이동/포기·문제변경/종료 입력에 따라 다음 노드를 결정합니다."""
    action = state.get("user_action", "guess")
    if action == "quit":
        return END
    if action == "move_camera":
        return "camera_navigator"
    if action == "skip_problem":
        return "skip_problem"
    if state.get("is_safe_and_valid", False):
        return "reward"
    if state.get("attempt_count", 0) >= 3:
        return "video_remediation"
    return "difficulty_reasoning"


def route_after_next_round(state: DetectiveState) -> Literal["difficulty_reasoning", "__end__"]:
    """다음 라운드 진행 여부에 따라 루프백하거나 종료합니다."""
    if state.get("user_action") == "next_round":
        return "difficulty_reasoning"
    return END


def create_checkpointer(db_path: str | Path = "geoquiz_checkpoints.db"):
    """Create a SqliteSaver checkpointer, falling back to InMemorySaver if unavailable."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return InMemorySaver()


def build_graph(checkpointer=None):
    """Compile and return the GeoQuiz Detective StateGraph."""
    builder = StateGraph(DetectiveState)

    # Nodes
    builder.add_node("intake", intake_node)
    builder.add_node("practice", practice_node)
    builder.add_node("difficulty_reasoning", difficulty_reasoning_node)
    builder.add_node("street_view_tool", street_view_tool_node)

    # Parallel Visual Analysis Fan-out
    builder.add_node("sign_analyzer", sign_analyzer_node)
    builder.add_node("architecture_analyzer", architecture_analyzer_node)
    builder.add_node("nature_analyzer", nature_analyzer_node)

    # Reflection & Supervision Loop
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("storyteller", storyteller_node)
    builder.add_node("guardrail_reflector", guardrail_reflector_node)

    # Interactive Guess & Remediation / Reward
    builder.add_node("guess_hitl", guess_hitl_node)
    builder.add_node("camera_navigator", camera_navigator_node)
    builder.add_node("skip_problem", skip_problem_node)
    builder.add_node("reward", reward_node)
    builder.add_node("video_remediation", video_remediation_node)
    builder.add_node("next_round_hitl", next_round_hitl_node)

    # Edges
    builder.add_conditional_edges(
        START,
        route_check_history,
        {"intake": "intake", "difficulty_reasoning": "difficulty_reasoning"},
    )
    builder.add_edge("intake", "practice")
    builder.add_edge("practice", "difficulty_reasoning")
    builder.add_edge("difficulty_reasoning", "street_view_tool")

    # Parallel Fan-out & Fan-in
    builder.add_edge("street_view_tool", "sign_analyzer")
    builder.add_edge("street_view_tool", "architecture_analyzer")
    builder.add_edge("street_view_tool", "nature_analyzer")

    builder.add_edge("sign_analyzer", "supervisor")
    builder.add_edge("architecture_analyzer", "supervisor")
    builder.add_edge("nature_analyzer", "supervisor")

    builder.add_edge("supervisor", "storyteller")
    builder.add_edge("storyteller", "guardrail_reflector")

    builder.add_conditional_edges(
        "guardrail_reflector",
        route_after_guardrail,
        {"supervisor": "supervisor", "guess_hitl": "guess_hitl"},
    )

    builder.add_conditional_edges(
        "guess_hitl",
        route_after_guess,
        {
            "camera_navigator": "camera_navigator",
            "skip_problem": "skip_problem",
            "reward": "reward",
            "video_remediation": "video_remediation",
            "difficulty_reasoning": "difficulty_reasoning",
            END: END,
        },
    )
    builder.add_edge("camera_navigator", "street_view_tool")
    builder.add_edge("skip_problem", "difficulty_reasoning")

    builder.add_edge("reward", "next_round_hitl")
    builder.add_edge("video_remediation", "next_round_hitl")

    builder.add_conditional_edges(
        "next_round_hitl",
        route_after_next_round,
        {"difficulty_reasoning": "difficulty_reasoning", END: END},
    )

    if checkpointer is None:
        checkpointer = create_checkpointer()

    return builder.compile(checkpointer=checkpointer)


# Default compiled graph instance
graph = build_graph()
