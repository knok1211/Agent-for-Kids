"""Automated workflow tests for the conversational 3-stage Kids Country Street-View Quiz."""

import json
import os
import uuid
from pathlib import Path
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import nodes
from graph import build_graph
from state import (
    CATEGORIES,
    QuizDialogDecision,
    VideoSummaryPlan,
)


class FakeStructuredLLM:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages, *args, **kwargs):
        if self.schema is QuizDialogDecision:
            sys_text = str(messages[0].content)
            user_line = str(messages[-1].content).split("아이의 새 입력:")[-1].strip()
            expected = sys_text.split("현재 문제 정답 나라:")[1].split("(")[0].strip()

            if "힌트" in user_line or "어려워" in user_line:
                if "힌트1(위성사진) 제공됨: False" in sys_text:
                    return QuizDialogDecision(
                        intent="need_hint1",
                        reply_message="위성사진을 함께 볼까요? 어느 대륙인지 찾아보세요!",
                    )
                return QuizDialogDecision(
                    intent="need_hint2",
                    reply_message="수도 이름과 기후 특징 힌트를 드릴게요!",
                )
            if "?" in user_line and expected not in user_line:
                return QuizDialogDecision(
                    intent="chat",
                    reply_message="좋은 질문이에요! 주변 건물과 나무를 살펴보세요.",
                )
            if expected == user_line:
                return QuizDialogDecision(intent="guess_correct", reply_message="정답이에요!")
            return QuizDialogDecision(intent="guess_wrong", reply_message="아쉬워요! 영상을 보고 다시 도전해요.")

        if self.schema is VideoSummaryPlan:
            return VideoSummaryPlan(study_points=["핵심 지리 포인트 1", "핵심 지리 포인트 2"])

        raise ValueError(f"Unexpected schema: {self.schema}")


class FakeLLM:
    def with_structured_output(self, schema):
        return FakeStructuredLLM(schema)


def test_quiz_bank_structure():
    bank_path = Path(__file__).with_name("quiz_bank.json")
    with bank_path.open("r", encoding="utf-8") as f:
        bank = json.load(f)

    assert list(bank.keys()) == CATEGORIES == ["건물", "교통시설", "자연"]
    total = 0
    for cat in CATEGORIES:
        items = bank[cat]
        assert len(items) == 9
        for stg in (1, 2, 3):
            assert len([q for q in items if q["stage"] == stg]) == 3
        total += len(items)
    assert total == 27


def test_satellite_zoom_by_age():
    os.environ["GOOGLE_MAPS_API_KEY"] = "test_key"
    orig_urlopen = nodes.urllib.request.urlopen

    class _DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    nodes.urllib.request.urlopen = lambda req, timeout=10: _DummyResp()
    try:
        url_young, lbl_young = nodes.fetch_satellite_image(37.5, 127.0, "아시아", age=6)
        url_mid, lbl_mid = nodes.fetch_satellite_image(37.5, 127.0, "아시아", age=9)
        url_old, lbl_old = nodes.fetch_satellite_image(37.5, 127.0, "아시아", age=12)
    finally:
        nodes.urllib.request.urlopen = orig_urlopen

    assert "zoom=6" in url_young and "저학년" in lbl_young
    assert "zoom=4" in url_mid and "중간" in lbl_mid
    assert "zoom=3" in url_old and "고학년" in lbl_old
    assert "maptype=satellite" in url_young


def test_full_3stage_country_quiz_workflow():
    nodes.llm = FakeLLM()
    nodes.fetch_street_view_image = lambda lat, lng, heading=0, fov=90: {
        "image_url": f"https://maps.googleapis.com/maps/api/streetview?location={lat},{lng}",
        "lat": lat,
        "lng": lng,
    }
    nodes.fetch_satellite_image = lambda lat, lng, continent, age: (
        f"https://maps.googleapis.com/maps/api/staticmap?center={lat},{lng}&zoom={6 if age <= 7 else 4}&maptype=satellite",
        f"저학년 맞춤 확대 (zoom=6 · {continent})" if age <= 7 else f"중간 확대 (zoom=4 · {continent})",
    )
    nodes.search_educational_youtube = lambda country, category, climate_hint, age: {
        "title": f"{country} 어린이 지리 탐험",
        "video_id": "test123",
        "url": "https://www.youtube.com/watch?v=test123",
        "channel": "키즈 지리",
        "study_points": [f"{country} 포인트 1", f"{country} 포인트 2"],
    }

    g = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}

    # 1. Start -> onboarding
    res = g.invoke({}, config)
    assert res["__interrupt__"][0].value["type"] == "onboarding"

    # 2. Onboarding (age=6, category='자연') -> Stage 1 Q1 (대한민국)
    res = g.invoke(Command(resume={"nickname": "지우", "age": 6, "category": "자연"}), config)
    assert res["__interrupt__"][0].value["type"] == "quiz"
    state = g.get_state(config).values
    assert state["current_stage"] == 1
    assert state["current_question"]["country"] == "대한민국"

    # 3. Conversational hint detection (no buttons):
    #    1st request -> hint1 (satellite), 2nd request -> hint2 (text), chat -> stays on quiz
    g.invoke(Command(resume="어려워요, 힌트 주세요"), config)
    assert g.get_state(config).values["hint1_used"] is True
    assert g.get_state(config).values["hint1_text"]

    g.invoke(Command(resume="하나 더 힌트 주세요"), config)
    assert g.get_state(config).values["hint2_used"] is True
    assert g.get_state(config).values["hint2_text"]

    g.invoke(Command(resume="나무가 많나요?"), config)
    assert g.get_state(config).values["last_action"] == "chat"

    # 4. Stage 1 Q1 correct ('대한민국') -> Stage 1 Q2 ('일본')
    g.invoke(Command(resume="대한민국"), config)
    assert g.get_state(config).values["question_index"] == 1

    # 5. Stage 1 Q2 wrong -> YouTube video_lesson -> video_done -> Stage 1 Q3 ('캐나다')
    res = g.invoke(Command(resume="브라질"), config)
    assert res["__interrupt__"][0].value["type"] == "video_lesson"
    g.invoke(Command(resume={"action": "video_done"}), config)
    assert g.get_state(config).values["question_index"] == 2

    # 6. Stage 1 Q3 correct ('캐나다') -> Retry wrong Q2 ('일본')
    g.invoke(Command(resume="캐나다"), config)
    state = g.get_state(config).values
    assert state["is_retry_phase"] is True
    assert state["current_question"]["country"] == "일본"

    # 7. Retry Q2 correct ('일본') -> Stage 2
    g.invoke(Command(resume="일본"), config)
    state = g.get_state(config).values
    assert state["current_stage"] == 2
    assert state["is_retry_phase"] is False
    assert state["total_solved"] == 3

    # 8. Stage 2 all 3 correct ('브라질', '미국', '그리스') -> Stage 3
    for ans in ["브라질", "미국", "그리스"]:
        g.invoke(Command(resume=ans), config)
    assert g.get_state(config).values["current_stage"] == 3

    # 9. Stage 3 all 3 correct ('아이슬란드', '노르웨이', '페루') -> Completed screen
    for ans in ["아이슬란드", "노르웨이", "페루"]:
        res = g.invoke(Command(resume=ans), config)
    assert res["__interrupt__"][0].value["type"] == "completed"
    state = g.get_state(config).values
    assert state["total_solved"] == 9
    assert state["completed_categories"] == ["자연"]

    # 10. Choose another category ('교통시설') -> Stage 1 starts
    res = g.invoke(Command(resume={"category": "교통시설"}), config)
    assert res["__interrupt__"][0].value["type"] == "quiz"
    state = g.get_state(config).values
    assert state["category"] == "교통시설"
    assert state["current_stage"] == 1
    assert state["total_solved"] == 0

    print("ALL CONVERSATIONAL 27-QUESTION QUIZ TESTS PASSED!")


if __name__ == "__main__":
    test_quiz_bank_structure()
    test_satellite_zoom_by_age()
    test_full_3stage_country_quiz_workflow()
