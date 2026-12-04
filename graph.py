"""LangGraph workflow definition for the 3-stage Kids Country Street-View Quiz."""

import sqlite3
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import (
    advance_question_node,
    complete_node,
    load_stage_node,
    onboarding_node,
    prepare_question_node,
    quiz_hitl_node,
    video_lesson_node,
)
from state import QuizState


def route_after_quiz_hitl(
    state: QuizState,
) -> Literal["quiz_hitl", "advance_question", "video_lesson"]:
    """Route based on conversational analysis: stay for hints/chat, advance on correct, or video on wrong."""
    action = state.get("last_action", "")
    if action in ("hint1", "hint2", "chat"):
        return "quiz_hitl"
    if action == "correct":
        return "advance_question"
    return "video_lesson"


def route_after_advance(
    state: QuizState,
) -> Literal["prepare_question", "load_stage", "complete"]:
    """Route to next question/retry, next stage, or completion screen."""
    action = state.get("last_action", "")
    if action == "next_stage":
        return "load_stage"
    if action == "all_completed":
        return "complete"
    return "prepare_question"


def route_after_complete(state: QuizState) -> Literal["load_stage", "__end__"]:
    """Continue to another category or end the session."""
    if state.get("last_action") == "start_new_category":
        return "load_stage"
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
    """Compile and return the Country Quiz StateGraph."""
    builder = StateGraph(QuizState)

    builder.add_node("onboarding", onboarding_node)
    builder.add_node("load_stage", load_stage_node)
    builder.add_node("prepare_question", prepare_question_node)
    builder.add_node("quiz_hitl", quiz_hitl_node)
    builder.add_node("video_lesson", video_lesson_node)
    builder.add_node("advance_question", advance_question_node)
    builder.add_node("complete", complete_node)

    builder.add_edge(START, "onboarding")
    builder.add_edge("onboarding", "load_stage")
    builder.add_edge("load_stage", "prepare_question")
    builder.add_edge("prepare_question", "quiz_hitl")

    builder.add_conditional_edges(
        "quiz_hitl",
        route_after_quiz_hitl,
        {
            "quiz_hitl": "quiz_hitl",
            "advance_question": "advance_question",
            "video_lesson": "video_lesson",
        },
    )
    builder.add_edge("video_lesson", "advance_question")

    builder.add_conditional_edges(
        "advance_question",
        route_after_advance,
        {
            "prepare_question": "prepare_question",
            "load_stage": "load_stage",
            "complete": "complete",
        },
    )

    builder.add_conditional_edges(
        "complete",
        route_after_complete,
        {"load_stage": "load_stage", END: END},
    )

    if checkpointer is None:
        checkpointer = create_checkpointer()

    return builder.compile(checkpointer=checkpointer)


graph = build_graph()
