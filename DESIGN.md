# 설계

## 흐름

```mermaid
flowchart LR
  P[사진 폴더<br/>읽기 전용] --> S0[Stage 0<br/>EXIF, 해시, 선명도, 묶기]
  S0 -->|대표만| A[1차 라벨<br/>GPT-6 Luna]
  S0 -->|대표만| B[2차 의견<br/>Gemini 3.5 Flash-Lite]
  A --> E{일치하고<br/>신뢰도 충분?}
  B --> E
  E -->|예| D[자동 확정]
  E -->|아니요| S2[재심사<br/>GPT-6.2 Sol]
  S2 -->|해결| D
  S2 -->|미해결| Q[검수 큐]
  D -->|4% 무작위| Q
  Q --> H[사람 확정]
  D --> PL[정리 계획 dry-run]
  H --> PL
  PL -->|승인 코드| X[실행기 + 매니페스트]
  X -->|되돌리기| P
```

## 모듈

| 파일 | 역할 |
| :-- | :-- |
| `imaging.py` | pHash, dHash, 선명도, EXIF, 메타데이터 없는 썸네일 |
| `stage0.py` | 스캔, 증분 갱신, 중복과 연사 묶기 |
| `schema.py` | 분류 체계, 출력 JSON Schema, 응답 파서 |
| `cost.py` | 토큰·비용 추산, 절감 시뮬레이터 |
| `adapters/codecs.py` | OpenAI, Gemini Batch JSONL 인코딩과 디코딩 |
| `adapters/live.py` | 공식 SDK로 전송, 조회, 수신 |
| `adapters/mock.py` | 같은 JSONL을 처리하는 모의 배치 서버(오류, 누락, 순서 섞임 포함) |
| `cascade.py` | 단계 진행, 에스컬레이션, 결정, 묶음 전파 |
| `review.py` | 검수 큐, 확정, 되돌리기, 골드셋 |
| `planner.py`, `executor.py` | dry-run 계획, 실행, 복구 |
| `evaluate.py`, `report.py` | 지표, 신뢰도 보정, 시각화 |
| `exporters.py` | CSV, JSONL, Hugging Face |
| `web/` | 로컬 대시보드(표준 라이브러리 HTTP 서버, 프레임워크 없는 JS) |

## 데이터 스키마 (작업 공간의 `studio.sqlite3`)

| 테이블 | 키 | 내용 |
| :-- | :-- | :-- |
| `photos` | `id`, `rel_path` | 해시, EXIF, 선명도, 묶음(`cluster_id`, `is_rep`), 중복(`duplicate_of`), 동반 파일 |
| `labels` | `photo_id + stage` | 모델이 낸 라벨 원본. `stage`는 `s1a`, `s1b`, `s2`, `flagship` |
| `decisions` | `photo_id` | 현재 결정. `source`는 `auto_s1`, `auto_s2`, `propagated`, `human`, `human_cluster` |
| `reviews` | `id` | 확정 기록과 이전 상태. 되돌리기에 사용 |
| `gold` | `photo_id` | 평가 정답 |
| `jobs`, `job_items` | `id` | 배치 작업과 요청별 상태 |
| `spend`, `failures` | | 요청별 토큰과 비용, 실패 횟수 |

모델 출력 스키마는 `category`, `subjects`, `grade`(A/B/C), `folder`, `confidence`, `reason`이며 모두 필수입니다. `category`와 `folder`는 분류 체계의 값만 허용합니다.

## 주요 결정과 이유

**선명도는 가장 선명한 구역에서, 가장 흐린 방향으로 잽니다.** 화면 전체로 재면 배경을 날린 피규어 사진이 흔들린 사진으로 나옵니다. 방향을 합치면 한쪽으로 흔들린 사진을 놓칩니다.

**촬영 시각이 가깝지 않은 사진은 256비트 해시로 다시 확인합니다.** 64비트 pHash만으로는 배치가 비슷한 서로 다른 스크린샷이 한 묶음이 됐습니다.

**1차 의견은 서로 다른 회사의 모델 두 개로 받습니다.** 불일치가 에스컬레이션의 신호이므로 같은 약점을 공유할 가능성을 줄입니다.

**재심사 모델에는 앞선 의견을 알려 주지 않습니다.** 알려 주면 답이 그쪽으로 끌립니다.

**목과 실제 API가 같은 경로를 지납니다.** 목 모드도 실제 JSONL 파일을 만들고, 제공사 형식의 결과를 같은 파서로 읽습니다. 바뀌는 것은 전송 부분뿐입니다.

**접수 여부가 불확실한 배치는 다시 보내지 않습니다.** 전송 중 연결이 끊기면 `unknown`으로 두고 사용자가 `jobs --retry` 또는 `--discard`로 정합니다. 자동 재시도는 두 번 과금될 수 있습니다.

**평가는 검수 큐가 아니라 무작위 표본으로 합니다.** 검수 큐에는 어려운 사진만 모여 있어 정확도가 실제보다 낮게 나옵니다.

## 실행기의 기록 순서

사진 한 장과 동반 파일이 한 묶음입니다.

1. 크기와 수정 시각이 계획과 같은지 확인
2. `intent`(원래 위치, 새 위치, SHA-256)를 기록하고 디스크에 동기화
3. 대상이 없을 때만 성공하는 방식으로 이동
4. `done` 기록
5. 묶음 중 하나라도 실패하면 이미 옮긴 파일을 되돌리고 `rolled_back` 기록

되돌리기는 매니페스트를 거꾸로 읽습니다. DB가 없어도 동작하고, 원래 자리에 새 파일이 생겼으면 덮어쓰지 않고 실패로 알립니다.
