# 사진 정리 스튜디오 (Cascade Labeler)

뒤섞인 사진 폴더를 싼 모델로 먼저 라벨링하고, 애매한 사진만 상위 모델과 사람이 다시 봅니다. 파일은 승인한 계획대로만 옮기고, 옮긴 뒤에도 되돌릴 수 있습니다.

구조는 [DESIGN.md](DESIGN.md), 검증 결과와 한계는 [REPORT.md](REPORT.md)에 있습니다.

## 설치 (Windows PowerShell)

Python 3.10 이상이 필요합니다.

```powershell
git clone https://github.com/hongjung37/cascade-labeler-studio
cd cascade-labeler-studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

HEIC 사진이 있으면 `pip install pillow-heif`를 추가하세요.

## 먼저 해 보기 (API 키 불필요)

```powershell
python -m cascade_studio --workspace outputs\cascade-demo demo
python -m cascade_studio --workspace outputs\cascade-demo serve --allow-execute
```

합성 사진 약 400장을 만들어 스캔, 라벨링, 평가, 정리 계획까지 실행합니다. 브라우저에서 http://127.0.0.1:8090 을 엽니다.

## 실제 사진에 쓰기

`.env.example`을 `.env`로 복사하고 키 두 개를 넣으세요. `.env`는 커밋되지 않습니다.

```powershell
$ws = "outputs\my-photos"                                   # 사진 폴더 밖이어야 합니다
python -m cascade_studio --workspace $ws init               # 설정과 분류 체계 파일 만들기
python -m cascade_studio --workspace $ws scan "F:\photos"   # 무료, 읽기 전용
python -m cascade_studio --workspace $ws estimate           # 예상 비용
python -m cascade_studio --workspace $ws label              # 보낼 양과 최대 비용만 표시
python -m cascade_studio --workspace $ws label --yes        # 전송. 나중에 다시 실행하면 이어짐
python -m cascade_studio --workspace $ws serve              # 검수(정리는 미리보기만)
python -m cascade_studio --workspace $ws plan               # 정리 계획과 승인 코드
python -m cascade_studio --workspace $ws execute --execute --approve <코드>
python -m cascade_studio --workspace $ws undo               # 실행 기록 보기
python -m cascade_studio --workspace $ws undo <기록 이름>
```

처음에는 사진 100~200장만 든 폴더로 시작하세요. 실제 토큰 사용량이 20건 이상 쌓이면 비용 추산이 가정값 대신 실측 평균으로 바뀝니다.

`label --yes`는 1차, 2차 의견, 재심사 전체에 대한 동의입니다. 누적 비용이 `budget_usd`(기본 $5)를 넘기 전에 멈춥니다. 1만 장이면 상한을 올려야 합니다.

Batch API는 보통 24시간 안에 끝납니다. `--wait`를 붙이면 끝날 때까지 기다립니다.

## 검수 단축키

| 키 | 동작 |
| :-- | :-- |
| `1` `2` `3` | A컷, B컷, C컷 |
| `Space` | 다음 모델의 의견으로 바꾸기 |
| `Enter` | 확정하고 다음 사진 |
| `Z` | 마지막 확정 되돌리기 |
| `Q`~`O` | 카테고리 고르기. 같은 키를 다시 누르면 하위 폴더 전환 |
| `F` | 원본 크기로 보기 |
| `←` `→` | 확정하지 않고 이동 |

한글 입력 상태에서도 동작합니다. 연사 묶음은 대표 한 장만 나오며, 확정하면 묶음 전체에 적용됩니다.

검수 목록은 네 가지입니다.

- **검수 대기**: 모델이 엇갈렸거나 재심사 후에도 신뢰도가 낮은 사진. 급한 순서입니다.
- **무작위 점검**: 자동 확정된 사진의 약 4%. 사람이 보지 않은 나머지가 얼마나 맞는지 추정합니다.
- **골드셋 만들기**: 평가용 무작위 표본. 모델 의견을 숨깁니다.
- **확정한 사진**: 직접 확정한 기록.

## 설정

`init`이 작업 공간에 만드는 파일을 고칩니다.

- `config.json`: 단계별 모델과 이미지 크기, 신뢰도 기준, 예산, 날짜 폴더, 이동 또는 복사
- `taxonomy.json`: 카테고리와 폴더. 이름을 바꾸면 모델 지시문과 출력 제약도 함께 바뀝니다

모델 단가는 `cascade_studio/data/model_prices.json`에 출처, 확인일과 함께 있습니다. 가격이 바뀌면 `prices`에 적용일이 다른 줄을 추가하세요.

## 안전 장치

- 기본은 항상 미리보기입니다. 실행하려면 옵션과 승인 코드가 모두 필요하고, 계획이 바뀌면 코드도 바뀝니다.
- 사진을 지우는 기능이 없습니다. 중복 파일은 `_정리대기/중복`으로 옮깁니다.
- 이름이 겹치면 덮어쓰지 않고 번호를 붙입니다. RAW와 XMP는 사진과 함께 움직입니다.
- 옮기기 전에 의도를 먼저 기록하므로 중간에 꺼져도 되돌릴 수 있습니다.
- 사진 폴더 안의 링크(심볼릭 링크, 정션)는 따라가지 않습니다. 건너뛴 링크는 스캔 결과에 알리고, 전에 스캔한 사진이면 라벨을 남겨 둡니다.
- 목 모드 라벨로는 실제 사진을 옮길 수 없습니다.
- API에는 EXIF를 뺀 썸네일만 보냅니다. 파일 이름과 위치 정보는 보내지 않습니다.
- 대시보드는 내 컴퓨터(127.0.0.1)에서만 열립니다.

**Lightroom 사용자**: 카탈로그에 등록된 사진을 여기서 옮기면 카탈로그의 연결이 끊깁니다. 가져오기 전 사진에 쓰거나, 옮긴 뒤 Lightroom에서 폴더를 다시 연결하세요.

**Google Drive**: 데스크톱용 Google Drive의 드라이브 경로를 그대로 지정하면 됩니다. 클라우드에만 있는 파일은 기본으로 건너뜁니다. 오프라인으로 내려받은 뒤 스캔하거나 `skip_cloud_only`를 `false`로 바꾸세요.

## 테스트

```powershell
python -m unittest discover -s tests
```
