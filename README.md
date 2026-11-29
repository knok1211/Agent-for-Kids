# 🕵️ GeoQuiz: 어린이 거리 탐험 탐정 (Kids Street-View Detective Agent)

> **Interactive Intelligent System Design - Topic 3 (*An Agent for Kids*)**  
> 어린이가 '탐정'이 되어 1인칭 **Google Street View** 속 시각적 단서를 탐색하고, **스캐폴딩(Scaffolding) 기반의 단계별 지리 학습**을 경험하는 LangGraph 멀티에이전트 시스템입니다.

---

## ✨ 핵심 기능

1. **연습 탐험(Tutorial) & 스캐폴딩 학습**
   - 첫 방문 시 탐정 등록(`intake_node`) 후 연습 문제(`practice_node`)로 간판·건물·자연 단서 읽는 법을 안내합니다.
   - 단순 위치 힌트가 아닌 지리·문화적 이유를 아이의 관심사에 맞춰 설명합니다.
2. **동적 난이도 추론 (`difficulty_reasoning_node`)**
   - 연령, 관심사, 학습 이력(`learning_history`), 취약 테마(`weak_themes`), 직전 오답을 종합 추론해 난이도(`easy`/`medium`/`hard`), 카메라 시야각(`target_fov`: 100/80/60), 힌트 전략을 동적으로 조정합니다.
3. **병렬 시각 단서 분석 & 안전/스포일러 검수 루프**
   - 거리뷰 이미지 수집 후 **간판·문자**, **건축·문화**, **자연·기후** 3개 에이전트가 병렬(Fan-out/Fan-in)로 단서를 추출합니다.
   - 수퍼바이저와 스토리텔러가 작성한 힌트를 검수관(`guardrail_reflector_node`)이 스포일러 노출·연령 눈높이·안전성 기준으로 검증하며, 불합격 시 최대 3회 Reflection 루프를 수행합니다.
4. **실패 구제 영상 큐레이션 & 크로스 에피소드 누적**
   - 3회 오답 시 YouTube Data API v3 및 자막(`youtube-transcript-api`)으로 어린이용 지리 교육 영상을 추천하고 로드뷰 시각 단서와 1:1로 연결해 복습합니다.
   - 정답 해결 시 지식 도감 카드(`knowledge_cards`)를 발급하며, 다음 라운드에서도 학습 이력과 취약 테마가 유지됩니다.

---

## 🏗️ 프로젝트 구조

```text
.
├── app.py              # Streamlit 기반 인터랙티브 UI (거리뷰 뷰어 + 대화창 + 상태 시각화)
├── graph.py            # LangGraph StateGraph 워크플로우 및 SqliteSaver 체크포인터
├── nodes.py            # 13개 에이전트/도구/HITL 노드 및 실시간 문제·API 연동
├── state.py            # DetectiveState 및 Structured Output 스키마 (Pydantic)
├── test_geoquiz.py     # Fake LLM 기반 오프라인 전체 워크플로우 통합 테스트
├── geoquiz.md          # 프로젝트 아키텍처 및 상세 설계 명세서
└── pyproject.toml      # Python 3.11+ 프로젝트 설정 및 의존성
```

---

## 🚀 시작하기

### 1. 요구 사항
- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/) 패키지 매니저

### 2. 의존성 설치
```bash
uv sync
```

### 3. 환경 변수 설정 (`.env`)
프로젝트 루트에 `.env` 파일을 생성하고 아래 키를 입력합니다.

```dotenv
GOOGLE_API_KEY=your_google_ai_studio_key        # Google AI Studio 키 (Gemini LLM용)
GOOGLE_MAPS_API_KEY=your_google_cloud_maps_key   # Google Cloud 키 (Street View Static API용)
YOUTUBE_API_KEY=your_google_cloud_youtube_key    # Google Cloud 키 (YouTube Data API v3용, 미입력 시 GOOGLE_MAPS_API_KEY 참조)
```

> **참고**:
> - `GOOGLE_API_KEY`는 Google AI Studio 전용 키(Gemini)로 사용되며, Maps/YouTube API에는 사용할 수 없습니다.
> - `GOOGLE_MAPS_API_KEY`와 `YOUTUBE_API_KEY`는 Google Cloud Console에서 해당 API를 활성화한 `AIza...` 키를 입력해야 합니다. API 키가 없거나 오류가 발생하면 화면에 에러 메시지가 표시됩니다.

### 4. Streamlit 앱 실행
```bash
uv run streamlit run app.py
```

---

## 🧪 테스트 실행

API 키 없이 Fake LLM으로 온보딩, 병렬 단서 분석, 스포일러 검수 루프, 카메라 조작, 3회 오답 영상 구제, 다음 라운드 상태 초기화 및 이력 유지까지 전체 그래프 흐름을 검증할 수 있습니다.

```bash
uv run python test_geoquiz.py
```
