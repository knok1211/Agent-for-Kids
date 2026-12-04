# 🌍 로드뷰로 떠나는 세계 나라 퀴즈 탐험 (Kids Country Quiz Agent)

어린이가 실제 **Google Street View** 거리뷰를 보고 **나라 이름**을 맞히며 지리와 문화를 배우는 3단계 학습형 멀티에이전트 퀴즈입니다.  
문제 출제·힌트 설명·정답 판정은 **Google Gemini LLM**, 거리뷰와 위성사진은 **Google Maps API**, 오답 학습 영상은 **YouTube Data API v3**를 사용합니다.

---

## ✨ 핵심 기능

1. **사용자 맞춤형 온보딩**
   - 이름(닉네임) 직접 입력, 나이 버튼 선택(`5세 ~ 13세`), 관심사 카테고리 버튼 선택(`건물`, `교통시설`, `자연`).
2. **문제 은행(`quiz_bank.json`) 기반 3단계 × 3문항 = 총 9문항 출제 (전체 27문제)**
   - `건물`, `교통시설`, `자연` 3개 카테고리별로 1~3단계 난이도의 총 27문항이 `quiz_bank.json`에 저장되어 있으며, Google Maps JavaScript API (`StreetViewPanorama`)를 통해 마우스 드래그로 360° 회전 가능한 실시간 로드뷰를 제공합니다.
3. **대화 분석 기반 자동 스캐폴딩 힌트 (버튼 없음)**
   - 별도의 힌트 버튼 없이 아이가 대화창에 `"어려워요"`, `"힌트 주세요"`, `"어느 대륙인가요?"` 등을 입력하면 LLM(`QuizDialogDecision`)이 대화를 분석해 필요한 힌트를 자동으로 제공합니다.
   - **힌트 1 (시각적 힌트)**: Google Maps Static API(`maptype=satellite`) 위성사진과 LLM 위치 설명을 제공하며, **나이에 따라 확대 범위가 자동 조절**됩니다 (`5~7세` zoom 6 / `8~10세` zoom 4 / `11~13세` zoom 3).
   - **힌트 2 (텍스트 힌트)**: LLM이 해당 국가의 수도 이름과 기후·지리적 특징을 스포일러 없이 설명합니다.
4. **LLM 유연한 정답 판별 & 오답 YouTube 학습 & 단계별 재도전**
   - LLM이 어린이 눈높이의 답안·오타를 유연하게 판별합니다.
   - 오답 시 YouTube Data API v3로 관련 어린이 지리 영상을 검색해 재생하고 자막을 요약해 주며, 해당 단계의 모든 문제를 푼 후 **틀렸던 문제를 다시 풀어야** 다음 단계로 진입합니다.
5. **학습 완료 축하 & 다른 카테고리 추천**
   - 3단계 9문항 완료 시 풍선 애니메이션과 트로피 축하 화면을 제공하고, 아직 완료하지 않은 다른 카테고리를 추천합니다.

---

## 🏗️ 프로젝트 구조

```text
.
├── app.py              # Streamlit 기반 어린이 맞춤형 퀴즈 UI (실시간 로딩 상태 & YouTube 플레이어)
├── graph.py            # LangGraph StateGraph 워크플로우 및 SqliteSaver 체크포인터
├── nodes.py            # Google Gemini, Street View, Maps Satellite, YouTube API 연동 노드
├── quiz_bank.json      # 3개 카테고리(건물/교통시설/자연) x 9문제 = 총 27문제 은행
├── state.py            # QuizState 및 Pydantic Structured Output 스키마
├── test_geoquiz.py     # 3단계 퀴즈·힌트·오답 영상·재도전 통합 테스트
└── pyproject.toml      # Python 3.11+ 프로젝트 설정 및 의존성
```

---

## 🚀 시작하기

### 1. 의존성 설치
```bash
uv sync
```

### 2. API 키 발급 및 환경 변수 설정 (`.env`)

프로젝트 루트에 `.env` 파일을 생성하고(`.env.example` 참고) 아래 키를 설정합니다.

#### ① Google AI Studio (`GOOGLE_API_KEY`)
- [Google AI Studio](https://aistudio.google.com/app/apikey)에서 Gemini API 키를 발급받아 입력합니다.
- 대화 분석, 힌트 설명 생성, 정답 판정, 유튜브 자막 요약(`gemini-3.5-flash-lite`)에 사용됩니다.

#### ② Google Cloud Console (`GOOGLE_MAPS_API_KEY`, `YOUTUBE_API_KEY`)
- [Google Cloud Console](https://console.cloud.google.com/apis/library)에서 프로젝트를 생성하고 **결제 계정(Billing)을 연결**한 뒤, 아래 4개 API를 **사용(Enable)** 설정합니다:
  1. **Maps JavaScript API** — 마우스 드래그 가능한 360° 실시간 로드뷰(`StreetViewPanorama`)
  2. **Street View Static API** — 파노라마 좌표 검증 및 정적 로드뷰 이미지
  3. **Maps Static API** — 힌트 1 나이별 확대 위성사진(`maptype=satellite`)
  4. **YouTube Data API v3** — 오답 시 학습 영상 검색
- 발급받은 `AIza...` 형식의 키를 `GOOGLE_MAPS_API_KEY`에 입력합니다. (`YOUTUBE_API_KEY`를 비워두면 `GOOGLE_MAPS_API_KEY`를 자동으로 참조합니다.)

```dotenv
GOOGLE_API_KEY=your_google_ai_studio_key        # Google AI Studio 키 (Gemini LLM용)
GOOGLE_MAPS_API_KEY=your_google_cloud_maps_key   # Google Cloud 키 (Maps JS + Street View Static + Maps Static용)
YOUTUBE_API_KEY=                                 # 선택: 별도 YouTube 키가 없을 경우 비워두면 GOOGLE_MAPS_API_KEY 사용
```

### 3. Streamlit 앱 실행
```bash
uv run streamlit run app.py
```

### 4. 통합 테스트 실행
```bash
uv run python test_geoquiz.py
```
