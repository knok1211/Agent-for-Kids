# Project Specification: 어린이 거리 탐험 탐정 (GeoQuiz: Kids Street-View Detective Agent)

## 1. 프로젝트 개요 (Project Overview)
* **주제**: Interactive Intelligent System Design - Topic 3 (*An Agent for Kids*)
* **목적**: 기존의 단방향 위성/거리뷰 퀴즈(GeoGuessr 등)를 넘어, 어린이가 '탐정'이 되어 1인칭 **Google Street View** 속 시각적 단서를 탐색하고, **스캐폴딩(Scaffolding) 기반의 단계별 지리 학습**을 경험하는 대화형 멀티에이전트 시스템 구축.
* **핵심 차별점**:
  1. **연습 탐험(Tutorial) & 스캐폴딩 학습**: 실전 문제 전 단서 탐색법을 연습하고, 단순 위치가 아닌 지리·문화적 개념을 가르쳐주는 힌트 제공.
  2. **동적 난이도 추론 (`Difficulty Reasoning Agent`)**: 아이의 연령, 관심사, 이전 라운드 성취도 및 오답 유형을 종합 추론하여 카메라 화각(FOV)·단서 복잡도·어휘 수준을 실시간 조율.
  3. **실패 구제 및 영상 큐레이션 (`Video Curator & Clue Matcher`)**: 3회 오답 시 좌절을 방지하기 위해 관련 지리 교육 유튜버 영상을 추천하고, 영상 속 내용과 현재 로드뷰의 시각 단서를 1:1로 연결해 복습 지원.
  4. **에피소드 간 학습 상태 누적 (`Cross-Episode Progression`)**: 한 라운드 종료 후 다음 탐험으로 이어질 때 취약 테마 복습 출제 및 지식 도감 카드 누적.

---

## 2. 기술 스택 (Tech Stack)
* **Language**: Python 3.11+
* **Agent Framework**: `langgraph`, `langchain`, `langchain-openai` (또는 `langchain-google-genai`)
* **External APIs & Tools**:
  * **Google Street View Static API**: 위도/경도, 방위각(`heading`), 시야각(`fov`), 상하각(`pitch`) 기반 거리뷰 이미지 수집.
  * **YouTube Data API v3 & `youtube-transcript-api`**: 교육용 지리 영상 검색 및 자막 기반 시각 단서 매칭.
* **Persistence**: `SqliteSaver` (또는 `InMemorySaver`)를 활용한 `thread_id` 기반 HITL(Human-in-the-Loop) 및 학습 이력 상태 유지.
* **UI (Optional for Demo)**: Streamlit 또는 Gradio (로드뷰 이미지, 대화창, 현재 활성화된 에이전트 노드 및 탐정 노트 State 시각화).

---

## 3. 공유 상태 스키마 설계 (`DetectiveState`)

LangGraph의 모든 노드와 서브에이전트가 공유하는 중앙 상태(`TypedDict`)입니다. 병렬 실행 및 이력 누적을 위해 `Annotated`와 Reducer(`add_messages`, `operator.add`)를 사용합니다.

```python
import operator
from typing import Annotated, Literal, TypedDict, Optional
from langgraph.graph.message import AnyMessage, add_messages

class VisualClues(TypedDict):
    sign_and_text: str          # 간판, 표지판 언어 및 문구 (스포일러 제외)
    spoiler_keywords: list[str] # 출제 시 절대 노출 금지할 정답 지명 리스트
    architecture: str           # 건물 양식, 지붕, 도로 및 교통 특징
    nature_and_climate: str     # 식생(가로수), 지형, 날씨 단서

class LearningRecord(TypedDict):
    place_name: str
    geo_concept: str            # 학습한 지리 개념 (예: "현무암 돌담", "지중해성 기후")
    is_solved: bool
    attempts_used: int

class DetectiveState(TypedDict):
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
    visual_clues: VisualClues
    
    # 5. 수퍼바이저 & 안전 검수 (Reflection Loop)
    draft_message: str          # 스토리텔러가 작성한 퀴즈/힌트 초안
    critique_history: Annotated[list[str], operator.add] # 검수관 피드백 누적 (Reflexion)
    is_safe_and_valid: bool     # 검수 통과 여부
    reflection_count: int       # 무한 루프 방지용 카운터 (최대 3회)
    
    # 6. 추리 진행 및 결과
    attempt_count: int          # 현재 문제 오답 횟수 (최대 3회)
    hints_given: Annotated[list[str], operator.add] # 중복 방지를 위한 제공된 힌트 기록
    user_action: Literal["guess", "move_camera", "next_round", "quit"]
    last_user_input: str
    recommended_video: Optional[dict] # 실패 시 추천된 유튜브 영상 및 단서 매칭 해설
```

---

## 4. 전체 멀티에이전트 워크플로우 아키텍처

```mermaid
graph TD
    START([START]) --> CheckHistory{"탐정 기록 확인<br/>(is_first_visit)"}

    CheckHistory -- "True (첫 방문)" --> Intake["1. 탐정 등록 (HITL)<br/>나이·관심사 수집"]
    Intake --> Practice["2. 연습 탐험 에이전트<br/>단서 탐색법 1문항 연습 (HITL)"]
    Practice --> DiffAgent

    CheckHistory -- "False (다음 라운드)" --> DiffAgent

    subgraph CoreLoop ["핵심 탐험 및 추리 루프"]
        DiffAgent["3. 난이도·학습목표 추론 에이전트"]
        StreetTool[["4. Google Street View ToolNode"]]
        
        DiffAgent --> StreetTool
        StreetTool --> SignAgent["5-A. 간판·문자 분석"]
        StreetTool --> ArchAgent["5-B. 건축·문화 분석"]
        StreetTool --> NatureAgent["5-C. 자연·기후 분석"]
        
        SignAgent --> Supervisor{"6. 탐정 본부 수퍼바이저"}
        ArchAgent --> Supervisor
        NatureAgent --> Supervisor
        
        Supervisor --> StoryAgent["7. 지리 튜터 스토리텔러"]
        StoryAgent --> Guardrail{"8. 안전·스포일러·눈높이 검수관"}
        Guardrail -. "불합격 (reflection_count < 3)" .-> Supervisor
        Guardrail -. "합격" .-> Guess["9. 추리 및 시점 탐색 (HITL)"]
        
        Guess -. "user_action == move_camera" .-> CamAgent["카메라 탐색 에이전트"] --> StreetTool
        Guess -. "오답 (attempt_count < 3)" .-> DiffAgent
    end

    Guess -. "정답 성공!" .-> Reward["10-A. 사건 해결 & 지식 카드 발급"]
    Guess -. "3회 오답 (학습 지원)" .-> VideoAgent["10-B. 교육 영상 큐레이션 & 단서 매칭"]

    Reward --> NextRound{"다음 탐험 여부 (HITL)"}
    VideoAgent --> NextRound
    NextRound -. "next_round" .-> DiffAgent
    NextRound -. "quit" .-> END([END])
```

---

## 5. 노드 및 에이전트 상세 명세 (Node Specifications)

### Phase 1: 온보딩 및 난이도 추론
1. **`intake_node` (탐정 등록 - HITL)**
   * `interrupt()`를 호출하여 사용자의 `age`와 `interest`를 입력받음.
   * 입력 완료 후 `is_first_visit = True`로 설정하여 연습 탐험으로 이동.
2. **`practice_node` (연습 탐험 튜토리얼 - HITL)**
   * 고정된 쉬운 샘플 장소(예: 에펠탑 앞 또는 남산타워 인근)의 로드뷰를 보여주며 간판·건물·자연 단서를 읽는 법을 안내.
   * 아이가 간단한 연습 질문을 맞히면 `is_first_visit = False`로 업데이트하고 실전 탐험(`difficulty_reasoning_node`)으로 진입.
3. **`difficulty_reasoning_node` (난이도·학습목표 추론 에이전트)**
   * **Structured Output (`DifficultyPlan`)** 사용.
   * **입력**: `age`, `interest`, `learning_history`, `weak_themes`, `attempt_count`.
   * **로직**:
     * *신규 라운드 시작 시*: 이전 라운드에서 실패한 `weak_themes`가 있다면 이를 보완할 수 있는 장소를 선정하고, 연속 정답 시 난이도를 상향(`target_fov` 축소).
     * *오답 후 재진입 시*: 아이의 직전 오답(`last_user_input`)과 정답의 지리적 거리를 추론하여 난이도를 한 단계 낮추고, 더 구체적인 단서를 제공하도록 `hint_strategy` 수정.

### Phase 2: 도구 호출 및 병렬 시각 분석
4. **`street_view_tool_node` (Google Street View 수집 도구)**
   * `target_place`의 좌표(`lat`, `lng`), `heading`, `target_fov`를 조합하여 Google Street View Static API URL을 생성하고 이미지를 로드.
5. **병렬 시각 단서 분석 팀 (Parallel Fan-out Nodes)**
   * `street_view_tool_node` 완료 후 3개 노드가 동시에 실행되어 `visual_clues` 딕셔너리(`operator.or_` 리듀서 적용)를 채움:
   * **`sign_analyzer_node`**: 이미지 내 텍스트/언어를 판독하고, 정답 지역명이 포함된 단어를 `spoiler_keywords`에 격리.
   * **`architecture_analyzer_node`**: 건물 지붕, 외벽 재질, 도로 표식 등 인문·문화적 단서 추출.
   * **`nature_analyzer_node`**: 가로수 수종, 산/바다 지형, 기후적 특징 추출.

### Phase 3: 조율 및 안전·스포일러 검수 루프 (Reflection)
6. **`supervisor_node` (탐정 본부 수퍼바이저)**
   * `visual_clues`, `difficulty_level`, `hints_given`, `critique_history`를 종합하여 이번 턴에 스토리텔러가 활용할 단서와 톤앤매너를 결정.
7. **`storyteller_node` (지리 튜터 스토리텔러)**
   * 아이의 `interest`(예: 공룡 탐험가 컨셉)를 반영해 퀴즈 또는 단계별 지리 개념 힌트를 작성 (`draft_message` 업데이트).
   * 단순 위치 힌트가 아닌 교육적 설명 포함 (예: *"지붕이 뾰족한 건 눈이 많이 내리는 곳이기 때문이에요!"*).
8. **`guardrail_reflector_node` (안전·스포일러·눈높이 검수관)**
   * **Structured Output (`GuardrailResult`: `is_passed: bool`, `critique: str`)** 사용.
   * **검수 기준**:
     1. `spoiler_keywords`에 포함된 정답 지명이 `draft_message`에 직접 노출되었는가?
     2. 아이의 `age`에 비해 너무 어려운 한자어나 전문 용어가 쓰였는가?
     3. 어린이에게 부적절하거나 위험한 표현이 있는가?
   * **분기**: 불합격 시 `critique`를 `critique_history`에 추가하고 `supervisor_node`로 루프백 (최대 3회). 합격 시 `guess_hitl_node`로 이동.

### Phase 4: 인터랙티브 추리 및 학습 보상/구제 분기
9. **`guess_hitl_node` (탐정 추리 대기 및 의도 분류 - HITL)**
   * 검증된 `draft_message`와 `current_image_url`을 사용자에게 출력하고 `interrupt()`로 입력 대기.
   * 사용자 입력이 들어오면 LLM Router가 의도(`user_action`)를 판별:
     * `"move_camera"`: `camera_navigator_node`로 분기.
     * `"guess"`: 정답 여부 판정(유사 표기/아이 눈높이 표현 허용). 정답이면 `reward_node`로, 오답이고 `attempt_count < 3`이면 `attempt_count += 1` 후 `difficulty_reasoning_node`로 복귀. 오답이 3회 누적되면 `video_remediation_node`로 분기.
10. **`camera_navigator_node` (카메라 탐색 에이전트)**
    * *"왼쪽 골목 보여줘"*, *"간판 확대해줘"* 등의 발화를 해석해 `heading`(±90도) 또는 `target_fov`(줌인)를 조정한 뒤 `street_view_tool_node` 재호출.
11. **`reward_node` (사건 해결 & 지식 카드 발급)**
    * 정답 축하 메시지와 함께 해당 장소의 핵심 지리 개념이 요약된 **지식 카드**를 `knowledge_cards`에 추가하고 `learning_history` 기록.
12. **`video_remediation_node` (교육 영상 큐레이션 & 단서 매칭 - 3회 실패 구제)**
    * YouTube API 도구를 호출해 해당 지역/지리 개념에 맞는 어린이 교육 유튜버 영상을 검색.
    * 영상 자막을 요약하여 *"추천 영상의 핵심 내용처럼, 방금 본 거리뷰의 [특정 건물/자연물]이 바로 이 지역의 특징이에요!"* 형태로 시각 단서와 연결된 복습 해설 제공.
    * `weak_themes`에 해당 테마를 추가하여 다음 라운드 복습 출제에 반영.
13. **`next_round_hitl_node` (다음 탐험 여부 결정)**
    * `interrupt()`로 계속 탐험할지 확인. 계속할 경우 `attempt_count = 0`, `hints_given = []` 등 라운드 변수를 초기화하되 `learning_history`, `weak_themes`, `knowledge_cards`는 유지한 채 `difficulty_reasoning_node`로 복귀.

---

## 6. 구현 단계별 가이드 (Implementation Roadmap for AI Assistant)

1. **Step 1 (`state.py`)**: `DetectiveState` 및 Pydantic/TypedDict 기반 Structured Output 스키마(`DifficultyPlan`, `GuardrailResult`, `UserIntent`) 정의.
2. **Step 2 (`tools.py`)**:
   * `fetch_street_view_image(lat, lng, heading, fov)` 구현 (Google Street View API 연동 및 API 키 미설정 시 테스트용 Mock 이미지 URL 반환 폴백 포함).
   * `search_educational_youtube(geo_concept, age)` 구현 (YouTube Data API 및 자막 추출 연동).
3. **Step 3 (`nodes.py`)**: 위 13개 노드 함수 구현 (모든 LLM 호출은 `ChatOpenAI` 또는 `ChatGoogleGenerativeAI`로 추상화하여 교체 용이하게 작성).
4. **Step 4 (`graph.py`)**: `StateGraph(DetectiveState)` 구성, 병렬 엣지(Fan-out/Fan-in) 및 조건부 라우팅 함수 연결, `SqliteSaver` 체크포인터 컴파일.
5. **Step 5 (`app.py`)**: Streamlit 기반 프로토타입 UI 구현:
   * 좌측: 로드뷰 이미지 뷰어 + 탐정 대화창 (`Command(resume=...)` 연동)
   * 우측: 실시간 에이전트 실행 로그 및 `DetectiveState`(탐정 노트, 난이도 추론 결과, 검수 피드백 루프, 지식 도감) 시각화 패널.