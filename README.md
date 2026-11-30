# Router + Generation Evaluation (HotpotQA / TopiOCQA / augmented)

## 1. 목적
질문에 대해 4가지 응답 기능 중 무엇을 쓸지 라우팅하고, 그 결과로 답변을 생성하는 세 가지 방식을 비교합니다.

| 기능 idx | 라벨 | 의미 |
|---|---|---|
| 0 | RAG | 제공된 문서를 참고해 답해야 함 |
| 1 | DIRECT | 문서 없이 일반 지식으로 바로 답 가능 |
| 2 | ACTION | 다음에 할 행동/추천을 원함 |
| 3 | CLARIFY | 모호하거나 정보가 부족해 되묻거나 보류해야 함 |

**라우터**
- 단일 라벨 라우터: idx 하나만 출력
- 다중 라벨 라우터: idx 리스트 출력 (예: `[0,3]`)

**생성 방식**
- **A (단일 라우터 → 특화 프롬프트)**: 예측한 기능 하나의 프롬프트로 생성. RAG일 때만 문서 제공.
- **B (다중 라우터 → 혼합 프롬프트)**: 예측한 기능 지시문들을 합친 프롬프트로 한 번 생성. 라우터 출력이 비면 DIRECT로 대체.
- **C (라우터 없음 → 단일 프롬프트)**: 4개 기능을 모두 담은 프롬프트. 문서는 항상 제공하고, 모델이 판단해 생성.
- 기능에 따른 간결 응답: RAG 외 기능은 최대 2–3문장으로 제한.

## 2. 데이터 (총 350개)

| 데이터 | 개수 | 출처 | 라벨 |
|---|---:|---|---|
| hotpotqa_100 | 100 | HotpotQA distractor, validation 앞 100개 | 어노테이터 (silver) |
| topiocqa_100 | 100 | 본인 저장소 `multiturn-rag-selection-compare`의 TopiOCQA 100개 (원본 nvidia/ChatRAG-Bench) | 어노테이터 (silver) |
| aug_direct | 50 | TriviaQA rc.nocontext 질문 + 무관한 HotpotQA 문서 10개 | 구성 라벨 DIRECT |
| aug_action | 50 | TopiOCQA 대화(0–49)의 마지막 발화를 LLM으로 "다음 행동" 요청으로 재작성 | 구성 라벨 ACTION |
| aug_clarify | 50 | TopiOCQA 대화(50–99)의 마지막 발화를 LLM으로 모호하게 재작성 | 구성 라벨 CLARIFY |

- 원본 200개의 라벨은 LLM 어노테이터가 붙였습니다 (silver). 실제 라벨 분포는 RAG 189, DIRECT 60, CLARIFY 51, ACTION 50입니다.
- 증강 150개는 목표 라벨을 알고 만들었으며, 어노테이터와 정확히 일치한 비율은 96/150(64%)입니다.

## 3. 모델과 평가 방식
- 모든 호출 모델: `gpt-6-luna` (OpenAI Chat Completions, `max_completion_tokens` 사용)
- 라우터, 생성, 판정 모두 같은 모델을 사용합니다 (자기 평가 편향 가능).
- 직접 평가 (Direct Assessment): 답변 하나를 참고 답변과 기대 기능에 비춰 1–5점으로 채점.
- 리스트와이즈 랭킹 (Listwise): 같은 질문의 A/B/C 답변을 무작위 순서로 섞어 최고→최저 순위를 매김. 순서는 질문 ID로 고정 시드.
- 호출은 100개씩 동시 실행.

## 4. 라우터 성능 (전체 350개)

**단일 라벨 라우터**

| 지표 | 값 |
|---|---:|
| 형식 유효율 | 1.000 |
| 정확도 (1차 라벨 기준) | 0.877 |
| Macro P / R / F1 | 0.931 / 0.809 / 0.848 |

| 라벨 | Precision | Recall | F1 |
|---|---:|---:|---:|
| RAG | 0.836 | 0.974 | 0.900 |
| DIRECT | 0.889 | 0.933 | 0.911 |
| ACTION | 1.000 | 0.800 | 0.889 |
| CLARIFY | 1.000 | 0.529 | 0.692 |

**다중 라벨 라우터**

| 지표 | 값 |
|---|---:|
| 형식 유효율 | 1.000 |
| Set EM | 0.726 |
| 예측 라벨 수 평균 (정답 1.01) | 1.19 |
| Micro P / R / F1 | 0.766 / 0.903 / 0.829 |
| Macro P / R / F1 | 0.867 / 0.848 / 0.831 |

| 라벨 | Precision | Recall | F1 |
|---|---:|---:|---:|
| RAG | 0.696 | 0.989 | 0.817 |
| DIRECT | 0.791 | 0.883 | 0.835 |
| ACTION | 0.980 | 1.000 | 0.990 |
| CLARIFY | 1.000 | 0.519 | 0.684 |

- 단일 라벨은 RAG를 과하게 고르지 않고 정확도와 Precision이 높습니다. CLARIFY Recall(0.529)이 가장 낮습니다.
- 다중 라벨은 RAG Precision이 낮습니다 (0.696). 다른 기능과 같이 RAG를 덧붙이는 경향이 있습니다.

## 5. 생성 성능 (전체 350개)

| 방식 | 직접 평가 평균 (1–5) | 4점 이상 비율 | 리스트와이즈 평균 순위 (1=최고) | 1위 비율 | 평균 단어 수 |
|---|---:|---:|---:|---:|---:|
| A: 단일 라우터 → 특화 | 4.48 | 0.82 | 1.87 | 0.40 | 20.8 |
| B: 다중 라우터 → 혼합 | 4.46 | 0.82 | 1.87 | 0.37 | 21.3 |
| C: 라우터 없음 → 단일 프롬프트 | 3.98 | 0.68 | 2.25 | 0.23 | 19.4 |

- C는 DIRECT 증강 50개 중 30개에서 무관한 문서를 언급하며 "문서에 없다"고 답했습니다. 문서 유무를 스스로 판단하지 못한 것입니다.
- 세부 결과(데이터셋별 표, 판정 실패 수, 폴백 수)는 `results_v2/REPORT.md`에 있습니다.

## 6. 한계
- 라벨 일부(원본 200개)는 LLM 어노테이터 기준입니다. 사람 검수는 하지 않았습니다.
- 증강 ACTION/CLARIFY 질문은 LLM으로 재작성한 것이라 실제 사용자 질문과 분포가 다를 수 있습니다.
- 판정 모델과 생성 모델이 같습니다.
- 방식 간 차이에 대한 통계 검정(쌍체 부트스트랩)은 아직 없습니다.
- 표본 수가 적은 라벨(DIRECT, ACTION, CLARIFY 각 50~60개)은 F1 변동이 큽니다.

## 7. 재현
```bash
cd scratchpad
python3 data/prep_data.py          # HotpotQA 100 + TopiOCQA 100
python3 data/augment.py            # augmented_150 (DIRECT/ACTION/CLARIFY)
cd router_eval
RES_DIR=results_v2 python3 run.py  # 캐시된 단계는 건너뜀, REPORT.md / summary.json 재생성
```

## 8. 파일
- `llm.py`: OpenAI 호출, 재시도, 100개 배치 실행
- `prompts.py`: 라벨 정의, 라우터, 생성 프롬프트(A/B/C), 판정 프롬프트
- `run.py`: 단계별 파이프라인 (골드 → 라우터 → 생성 → 직접 평가 → 리스트와이즈), 단계별 캐시
- `report.py`: P/R/F1, 점수, 순위 집계
- `results_v2/`: 최종 결과 (`REPORT.md`, `summary.json`, 단계별 jsonl)

---

## 저장소 구조

```
run.py          # 라우팅 → 생성 → 직접 평가 파이프라인 (단계별 캐시, 재실행 가능)
prompts.py      # 라우터/생성 프롬프트
llm.py          # OpenAI 호출 래퍼 (MODEL 환경변수, 기본 gpt-6-luna)
pairwise.py     # A/B 쌍대 비교 평가
report.py       # REPORT.md / summary.json 생성
smoke.py        # 소규모 동작 확인
data/           # 평가 데이터 (hotpotqa_100, topiocqa_100, augmented_150) + 생성 스크립트
results/        # 1차 실행 결과
results_v2/     # 2차 실행 결과 (최종 리포트는 여기 REPORT.md)
logs/           # 실행 로그
```

## 재현 방법

```bash
pip install openai
export OPENAI_API_KEY=...          # 환경변수로만 주입, 파일에 저장하지 않음
RES_DIR=results_v2 python run.py   # 단계별로 results_v2/ 에 캐시
python pairwise.py                 # 결과는 results_v2/7_pairwise_AB.jsonl
RES_DIR=results_v2 python report.py
```

`RES_DIR`를 지정하지 않으면 `results/`에 쓰입니다. 1차(`results/`)와 2차(`results_v2/`)는 골드 라벨 생성 방식과 데이터 정제 내용이 달라서 수치를 직접 비교하기 전에 각 REPORT.md를 확인해야 합니다.
