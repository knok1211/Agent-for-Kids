"""Automated workflow tests for GeoQuiz Detective Agent (offline with fake LLM)."""

import uuid
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import nodes
from graph import build_graph
from state import (
    ArchitectureAnalysis,
    DifficultyPlan,
    GuardrailResult,
    NatureAnalysis,
    PracticePlacePlan,
    SignAnalysis,
    UserIntent,
)


class FakeStructuredLLM:
    def __init__(self, schema, script_state):
        self.schema = schema
        self.script_state = script_state

    def invoke(self, messages, *args, **kwargs):
        if self.schema is PracticePlacePlan:
            return PracticePlacePlan(
                name="에펠탑 (파리)",
                country="프랑스",
                aliases=["에펠탑", "파리", "프랑스", "eiffel", "paris"],
                lat=48.8584,
                lng=2.2945,
                geo_concept="유럽의 철골 탑과 도시 광장",
                intro_clues="프랑스어 표지판과 높은 철제 탑, 넓은 잔디 광장이 보입니다.",
            )
        if self.schema is DifficultyPlan:
            self.script_state["difficulty_calls"] += 1
            return DifficultyPlan(
                difficulty_level="easy",
                target_fov=100,
                selected_place_name="제주도 성산일출봉 돌담길",
                country="대한민국",
                aliases=["제주", "제주도", "성산일출봉", "한국", "대한민국"],
                lat=33.4581,
                lng=126.9425,
                geo_concept="화산섬의 현무암 돌담과 바닷바람",
                hint_strategy="현무암 돌담과 바다 단서를 공룡 탐험에 비유해 설명하세요.",
                reasoning="테스트용 실시간 난이도 및 장소 생성",
            )
        if self.schema is SignAnalysis:
            return SignAnalysis(
                sign_and_text="한글로 된 해녀의 집 표지판과 올레길 안내 표식이 보입니다.",
                spoiler_keywords=["제주", "제주도", "성산일출봉", "대한민국"],
            )
        if self.schema is ArchitectureAnalysis:
            return ArchitectureAnalysis(
                architecture="구멍이 송송 뚫린 검은 현무암 돌담과 낮은 지붕의 집들이 보입니다.",
            )
        if self.schema is NatureAnalysis:
            return NatureAnalysis(
                nature_and_climate="푸른 바다와 야자수, 강한 바닷바람이 부는 해양성 기후입니다.",
            )
        if self.schema is GuardrailResult:
            self.script_state["guardrail_calls"] += 1
            return GuardrailResult(is_passed=True, critique="PASS")
        if self.schema is UserIntent:
            text = str(messages[-1].content).lower()
            is_correct = "제주" in text or "성산" in text
            return UserIntent(
                user_action="guess",
                is_correct_guess=is_correct,
                reason="테스트 판별",
            )
        raise ValueError(f"Unexpected schema: {self.schema}")


class FakeLLM:
    def __init__(self):
        self.script_state = {
            "difficulty_calls": 0,
            "guardrail_calls": 0,
            "story_calls": 0,
            "inject_spoiler_once": True,
        }

    def with_structured_output(self, schema):
        return FakeStructuredLLM(schema, self.script_state)

    def invoke(self, messages, *args, **kwargs):
        self.script_state["story_calls"] += 1
        if self.script_state["inject_spoiler_once"]:
            self.script_state["inject_spoiler_once"] = False
            return AIMessage(content="여기는 제주도 성산일출봉이에요! 검은 돌담을 보세요.")
        return AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "공룡 발자국이 남았을 것 같은 검은 돌담과 푸른 바다가 보여요! 어디일까요?",
                    "extras": {"signature": "test_sig"},
                }
            ]
        )


def test_full_detective_workflow():
    fake_llm = FakeLLM()
    nodes.llm = fake_llm
    nodes.fetch_street_view_image = lambda lat, lng, heading=0, fov=80: {
        "image_url": f"https://example.com/sv?lat={lat}&lng={lng}&heading={heading}&fov={fov}",
        "metadata": {"lat": lat, "lng": lng, "heading": heading, "fov": fov},
    }
    nodes.search_educational_youtube = lambda geo_concept, age, place_name="": {
        "title": f"{place_name} - {geo_concept}",
        "video_id": "test_vid",
        "url": "https://www.youtube.com/watch?v=test_vid",
        "channel": "Test Channel",
        "transcript_summary": f"{place_name}의 {geo_concept} 해설입니다.",
    }
    g = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}

    # 1. Start -> intake HITL
    res = g.invoke({"is_first_visit": True}, config)
    assert res["__interrupt__"][0].value["type"] == "intake"

    # 2. Intake answer -> practice HITL (dynamic practice place)
    res = g.invoke(Command(resume="9살, 공룡"), config)
    assert res["__interrupt__"][0].value["type"] == "practice"

    # 3. Practice answer -> difficulty -> street_view -> parallel 3 analyzers -> supervisor -> storyteller -> guardrail -> guess HITL
    res = g.invoke(Command(resume="에펠탑"), config)
    assert res["__interrupt__"][0].value["type"] == "guess"
    state = g.get_state(config).values
    assert state["age"] == 9
    assert state["interest"] == "공룡"
    assert state["is_first_visit"] is False
    assert state["reflection_count"] == 2
    assert len(state["critique_history"]) == 1
    assert state["visual_clues"]["sign_and_text"]
    assert state["visual_clues"]["architecture"]
    assert state["visual_clues"]["nature_and_climate"]

    # 4. Camera move ("왼쪽 봐줘") -> heading changes by -90 (270)
    res = g.invoke(Command(resume="왼쪽 봐줘"), config)
    assert res["__interrupt__"][0].value["type"] == "guess"
    state = g.get_state(config).values
    assert state["heading"] == 270

    # 4-1. Skip problem with region request ("우리나라 문제로 내줘") -> skip_problem_node -> new problem at guess HITL
    res = g.invoke(Command(resume="우리나라 문제로 내줘"), config)
    assert res["__interrupt__"][0].value["type"] == "guess"
    state = g.get_state(config).values
    assert state["attempt_count"] == 0
    assert state["last_user_input"] == "우리나라 문제로 내줘"
    assert len(state["learning_history"]) == 1
    assert state["learning_history"][0]["is_solved"] is False
    assert len(state["weak_themes"]) == 1

    # 5. Three wrong guesses -> video_remediation -> next_round HITL
    res = g.invoke(Command(resume="남극"), config)
    assert res["__interrupt__"][0].value["type"] == "guess"
    res = g.invoke(Command(resume="사막"), config)
    assert res["__interrupt__"][0].value["type"] == "guess"
    res = g.invoke(Command(resume="북극"), config)
    assert res["__interrupt__"][0].value["type"] == "next_round"

    state = g.get_state(config).values
    assert state["recommended_video"] is not None
    assert len(state["learning_history"]) == 2
    assert state["learning_history"][1]["is_solved"] is False

    # 6. Next round -> round variables reset, history preserved -> guess HITL
    res = g.invoke(Command(resume="다음"), config)
    assert res["__interrupt__"][0].value["type"] == "guess"
    state = g.get_state(config).values
    assert state["attempt_count"] == 0
    assert len(state["learning_history"]) == 2

    # 7. Correct guess -> reward -> next_round HITL -> quit -> END
    res = g.invoke(Command(resume="제주도!"), config)
    assert res["__interrupt__"][0].value["type"] == "next_round"
    state = g.get_state(config).values
    assert len(state["knowledge_cards"]) == 1
    assert len(state["learning_history"]) == 3
    assert state["learning_history"][2]["is_solved"] is True

    res = g.invoke(Command(resume="종료"), config)
    assert "__interrupt__" not in res or not res["__interrupt__"]
    print("ALL GEOQUIZ WORKFLOW TESTS PASSED!")


if __name__ == "__main__":
    test_full_detective_workflow()
