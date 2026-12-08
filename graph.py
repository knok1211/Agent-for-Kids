"""LangGraph workflow with ToolNode, Reflection Guardrail loop, and Parallel Remediation."""

import logging
import os
import sqlite3
import sys
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from nodes import (
    advance_question_node,
    complete_node,
    guardrail_node,
    hint0_rag_node,
    hint1_satellite_node,
    hint2_image_node,
    load_stage_node,
    onboarding_node,
    prepare_question_node,
    quiz_hitl_node,
    rag_tools,
    video_lesson_node,
    wrong_study_card_node,
    wrong_youtube_node,
)
from state import QuizState


def route_after_quiz_hitl(
    state: QuizState,
) -> str | list[str]:
    """Route to hint nodes, guardrail for chat/ambiguous, advance on correct, or parallel wrong remediation."""
    action = state.get("last_action", "")
    if action == "hint0":
        return "hint0_rag"
    if action == "hint1":
        return "hint1_satellite"
    if action == "hint2":
        return "hint2_image"
    if action in ("chat", "ambiguous"):
        return "guardrail"
    if action == "input_blocked":
        return "quiz_hitl"
    if action == "correct":
        return "advance_question"
    return ["wrong_youtube", "wrong_study_card"]


def route_after_hint0(state: QuizState) -> Literal["rag_tools", "guardrail"]:
    """Use LangGraph's tools_condition to route tool calls to ToolNode, otherwise proceed to guardrail."""
    if tools_condition(state) == "tools":
        return "rag_tools"
    return "guardrail"


def route_after_guardrail(
    state: QuizState,
) -> Literal["hint0_rag", "hint1_satellite", "hint2_image", "quiz_hitl"]:
    """Reflection loop: retry hint generation if guardrail failed, otherwise return to quiz_hitl."""
    if not state.get("guardrail_passed", True):
        action = state.get("last_action", "")
        if action == "hint0":
            return "hint0_rag"
        if action == "hint1":
            return "hint1_satellite"
        if action == "hint2":
            return "hint2_image"
    return "quiz_hitl"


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


def create_checkpointer(db_path: str | Path | None = None):
    """Initialize checkpoint storage before exposing it to the graph."""
    conn = None
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        if db_path is None:
            if sys.platform == "darwin":
                base = Path.home() / "Library" / "Application Support"
            else:
                base = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
                            or Path.home() / ".local" / "share")
            directory = base / "GeoQuiz"
            directory.mkdir(parents=True, exist_ok=True)
            db_path = directory / "geoquiz_checkpoints.db"

        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    except (ImportError, OSError, sqlite3.Error) as error:
        if conn is not None:
            conn.close()
        logging.getLogger(__name__).warning(
            "체크포인트 DB를 열 수 없어 메모리에 임시 저장합니다: %s", error
        )
        return InMemorySaver()


def build_graph(checkpointer=None):
    """Compile and return the Country Quiz StateGraph."""
    builder = StateGraph(QuizState)

    builder.add_node("onboarding", onboarding_node)
    builder.add_node("load_stage", load_stage_node)
    builder.add_node("prepare_question", prepare_question_node)
    builder.add_node("quiz_hitl", quiz_hitl_node)

    # Hint nodes + ToolNode (Tool Calling loop for hint0_rag)
    builder.add_node("hint0_rag", hint0_rag_node)
    builder.add_node("rag_tools", ToolNode(rag_tools))
    builder.add_node("hint1_satellite", hint1_satellite_node)
    builder.add_node("hint2_image", hint2_image_node)
    builder.add_node("guardrail", guardrail_node)

    # Parallelization (Sectioning): YouTube search + Study Card generation
    builder.add_node("wrong_youtube", wrong_youtube_node)
    builder.add_node("wrong_study_card", wrong_study_card_node)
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
            "hint0_rag": "hint0_rag",
            "hint1_satellite": "hint1_satellite",
            "hint2_image": "hint2_image",
            "guardrail": "guardrail",
            "quiz_hitl": "quiz_hitl",
            "advance_question": "advance_question",
            "wrong_youtube": "wrong_youtube",
            "wrong_study_card": "wrong_study_card",
        },
    )

    # Tool Calling loop for hint0_rag
    builder.add_conditional_edges(
        "hint0_rag",
        route_after_hint0,
        {"rag_tools": "rag_tools", "guardrail": "guardrail"},
    )
    builder.add_edge("rag_tools", "hint0_rag")

    builder.add_edge("hint1_satellite", "guardrail")
    builder.add_edge("hint2_image", "guardrail")

    # Reflection loop on guardrail
    builder.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {
            "hint0_rag": "hint0_rag",
            "hint1_satellite": "hint1_satellite",
            "hint2_image": "hint2_image",
            "quiz_hitl": "quiz_hitl",
        },
    )

    # Parallel Fan-in to video_lesson
    builder.add_edge("wrong_youtube", "video_lesson")
    builder.add_edge("wrong_study_card", "video_lesson")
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


def save_graph_image(output_path: str | Path = "graph.png", compiled_graph=None) -> Path:
    """Render the compiled LangGraph workflow as a PNG image file."""
    target_graph = compiled_graph or graph
    png_bytes = target_graph.get_graph().draw_mermaid_png()
    out_file = Path(output_path)
    out_file.write_bytes(png_bytes)
    return out_file


graph = build_graph()


if __name__ == "__main__":
    saved = save_graph_image()
    print(f"Saved LangGraph visualization to: {saved.resolve()}")
