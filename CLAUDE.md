# 사진 분류 자동화

드라마 촬영 스틸컷(~1000장)에서 초점 나간 사진과 중복 사진을 자동으로 걸러내고, 쓸만한 사진만 `ok/` 폴더에 복사하는 도구.

**원본 파일은 절대 이동/삭제하지 않는다.**

---

## 환경

- Python 3.12 / Windows 11
- 패키지 설치: `pip install opencv-python numpy imagehash tqdm mediapipe`
  - Pillow는 기존 설치되어 있음
  - `mediapipe`는 눈 감김 감지용. 미설치 시 눈 감김 단계만 자동 비활성화(나머지는 정상 동작)

---

## 프로젝트 구조

```
사진 분류 자동화/
├── CLAUDE.md
├── filter_photos.py       ← 메인 스크립트
├── config.json            ← 임계값 설정
├── face_landmarker.task   ← 눈 감김 감지용 mediapipe 모델 (필수, ~3.7MB)
└── requirements.txt
```

---

## 실행 방법

```powershell
python filter_photos.py --input "사진이 들어있는 폴더 경로"
```

예시:
```powershell
python "C:\Users\bamboo\Desktop\wooboy\work space\사진 분류 자동화\filter_photos.py" --input "D:\스틸컷\EP01"
```

---

## 출력 결과

```
입력폴더/
├── ok/               ← 최종 선택 사진 복사본 (종합 점수 ≥ score_cutoff)
└── result_report.txt ← 탈락 목록 + 통계 요약 + 최종 선택 점수 랭킹
```

처리는 4단계: `[1/4] 분석 → [2/4] 중복 → [3/4] 종합 점수 랭킹 → [4/4] 복사`.
복사 직전 `ok/` 폴더의 기존 **파일**을 비우고 채운다(재실행 시 이전 선택분 누적 방지.
하위 폴더는 건드리지 않으며 원본은 불변). `ok/`는 도구가 관리하는 출력 폴더다.

---

## config.json 파라미터

| 키 | 기본값 | 설명 |
|----|--------|------|
| `blur_threshold` | 10 | (중앙 얼굴 영역) 이 값 미만 = 흐린 사진으로 탈락. 높이면 더 엄격 |
| `duplicate_hash_distance` | 4 | 이 값 이하 = 중복으로 간주. 높이면 더 공격적으로 제거 |
| `keep_per_group` | 3 | 중복 그룹에서 blur 상위 N장 유지(나머지 탈락). 키우면 회수율↑ 컬링↓ |
| `max_peripheral_faces` | 8 | 중앙 밖 얼굴이 이 값 초과면 군중샷으로 탈락 |
| `center_zone_ratio` | 0.6 | 가로 기준 '중앙' 영역 비율(얼굴 위치 판정용) |
| `eye_blink_threshold` | 0.5 | 포커스 얼굴 눈 감김(0~1) 점수가 이 값 초과면 눈 감은 컷으로 탈락. 낮추면 더 엄격 |
| `eye_max_faces` | 3 | 중앙(포커스) 얼굴이 이 값 초과면 눈 감김 판정 생략(앙상블/군중 컷 보호) |
| `score_cutoff` | 70 | 게이트(흐림/군중/눈/중복) 통과 후 매기는 0~100 종합 점수가 이 값 미만이면 탈락. 높이면 더 적극적 선별 |
| `score_weights` | focus 0.4 / eye 0.2 / exposure 0.2 / composition 0.2 | 종합 점수 가중치(합 1.0 전제). focus=선명도(백분위), eye=눈 뜸, exposure=노출, composition=구도 |
| `rank_prefix` | false | true면 ok 복사본 파일명 앞에 `087_`처럼 점수 프리픽스 → 탐색기 이름순=잘 나온 순 |
| `workers` | 0 | 병렬 스레드 수. 0 = 자동(`CPU코어×2`, 최대 32) |
| `supported_extensions` | jpg/png 등 | 처리할 확장자 목록 |

> `eye_blink_threshold`·`score_cutoff`·`score_weights`·`rank_prefix`는 분석 캐시와 무관
> (탈락/선별 판정 시점에만 적용)이라 값만 바꿔 재실행하면 즉시 끝난다.
> 반면 `center_zone_ratio`·`eye_max_faces`를 바꾸면 분석값 자체가 달라지므로
> `analysis_cache.json`을 지우고 재분석해야 한다.
>
> **종합 점수(2차 선별)**: 기존 게이트는 '명백히 망한 컷'만 제거(통과율 높음)하므로,
> 그 위에 `rank_photos()`가 통과분에 0~100 점수를 매겨 `score_cutoff` 미만을 추가 컬링한다.
> focus(선명도)는 해당 촬영분 통과분 내 **백분위**로 상대 정규화(이 묶음에서 잘 나온 순),
> eye/exposure/composition은 0~1 절대 점수. 더 많이/적게 고르려면 `score_cutoff`를 조정.

임계값이 너무 엄격하거나 관대하다고 느껴지면 `config.json`만 수정하고 재실행.

### 임계값 튜닝 (`tune_threshold.py`)

PD가 손으로 고른 정답 폴더(기본 `선별_gold`)를 ground truth로 삼아 여러 설정의
**정답 회수율(recall)** 을 한 번에 비교한다. 분석 결과는 `analysis_cache.json`에
캐시되므로 첫 실행만 느리고(얼굴감지+pHash+눈 감김) 이후 임계값 실험은 수 초 내 끝난다.

```powershell
python tune_threshold.py --input "D:\스틸컷\EP01"
# keep_per_group × distance 그리드를 스윕해 회수율/최종 선택 수/중복 제거 수 표 출력
python tune_threshold.py --input "..." --keep 2,3 --distances 3,4,6 --target-recall 0.95
```

근거: keep_per_group=1(그룹당 1장)일 때 PD가 고른 컷이 '가장 선명한 1장'이 아니면
중복으로 탈락 → 회수율이 급락한다. keep_per_group=3, distance=4에서 중복 단계의
정답 손실이 0이 되는 것이 실측으로 확인됨(며느리 테스트셋 기준 65%→96.8%).

---

## 알고리즘 (수정 시 참고)

- **이미지 분석** (`analyze_photo()` in `filter_photos.py`)
  - 파일을 `np.fromfile()`로 **한 번만** 읽어 raw 바이트 확보
  - `cv2.imdecode(IMREAD_COLOR)`로 한 번만 디코드 → gray/RGB 파생
  - 얼굴 감지(Haar cascade) 후 **중앙 얼굴 영역**의 Laplacian 분산으로 blur 점수 계산
    (얼굴 없으면 전체 이미지). 같은 바이트로 pHash·주변부 얼굴 수·눈 감김·노출·구도도 동시 산출
    → `(score, hash, peripheral, eye, exposure, composition)` 반환. 분산이 낮을수록 흐린 이미지
  - 노출(`_exposure_score`): 평균 밝기가 0.35~0.65 대역을 벗어나거나 섀도/하이라이트 클리핑이
    클수록 감점한 0~1 절대 점수. 구도(`_composition_score`): 가장 큰 얼굴이 가로 중앙·적정
    크기일수록 높은 0~1(얼굴 없으면 중립 0.5). 둘 다 종합 랭킹용
  - 이미지 I/O를 절반으로 줄이기 위한 구조 (7000장+ 대응)

- **종합 점수 랭킹** (`rank_photos()` in `filter_photos.py`)
  - 게이트(흐림/군중/눈/중복)를 통과한 사진에만 0~100 종합 점수를 매겨 `score_cutoff`
    미만을 추가 컬링 → '망한 컷 제거'를 넘어 '잘 나온 컷 선별'로 만드는 2차 레이어
  - `score_weights`(focus/eye/exposure/composition, 합 1.0 전제) 가중합 × 100.
    focus는 통과분 내 **백분위**(`bisect`로 중간순위/n)로 상대 정규화 → 이 촬영분에서
    잘 나온 순. eye는 `1 - 눈감김`, exposure/composition은 분석값 그대로
  - `rank_prefix=true`면 ok 복사본 파일명에 `NNN_` 점수 프리픽스(탐색기 이름순=품질순)

- **눈 감김 감지** (`_max_focus_blink()` in `filter_photos.py`)
  - mediapipe **Tasks API** `FaceLandmarker`(`face_landmarker.task` 모델) blendshape 사용
  - 포커스(중앙) 영역 얼굴들의 `eyeBlinkLeft/Right` 평균(0~1, 클수록 감음) 중 **최댓값** 반환
    → 한 명이라도 눈 감으면 탈락. 포커스 얼굴이 `eye_max_faces` 초과면 판정 생략(None)
  - 모델 로드는 한글/공백 경로에서 `model_asset_path`(C++ 로더)가 실패하므로
    **파일 바이트를 읽어 `model_asset_buffer`로 전달**(`np.fromfile`과 동일 취지)
  - mediapipe `solutions.*` 구 API는 0.10.x에서 제거됨 → Tasks API만 사용. 스레드 안전하지
    않아 cascade와 마찬가지로 스레드 로컬 인스턴스 사용

- **분석 캐시** (`analyze_all()` in `filter_photos.py`)
  - 파일 size/mtime이 `analysis_cache.json`과 일치하면 재분석을 건너뜀 (`exposure` 필드
    없는 구버전 캐시는 자동으로 미적중 처리되어 재분석됨 — 노출/구도 추가로 스키마 확장됨)
  - 캐시 엔트리: `size/mtime/score/hash/peripheral/eye/exposure/composition`
  - 분석 결과는 탈락/선별 기준(`duplicate_hash_distance`·`eye_blink_threshold`·
    `score_cutoff`·`score_weights`)과 무관하므로 임계값/점수 스윕·재실행이 즉시 끝난다.
    단 `center_zone_ratio`·`eye_max_faces`는 분석값에 영향을 주므로 변경 시 캐시를 지울 것
  - `filter_photos.py`와 `tune_threshold.py`가 공유

- **병렬 처리** (`main()` 분석[1/4]·복사[4/4] 단계, `ThreadPoolExecutor`)
  - 분석 단계와 복사 단계를 멀티스레드로 처리 (I/O 대기 중첩)
  - `cv2.setNumThreads(1)`로 OpenCV 내부 스레딩과 경합 방지 (스레드당 1코어)
  - worker 수는 `config.json`의 `workers`로 조정 (0=자동)

- **중복 감지** (`find_duplicates()` in `filter_photos.py`)
  - 미리 계산한 pHash dict를 받아 Hamming distance만 비교 (파일 재읽기 없음)
  - 중복 그룹 내에서 blur score 상위 `keep_per_group`장 유지, 나머지 탈락
    (1=그룹당 1장. PD 선택이 최선명 컷이 아닐 때 보호하려면 키울 것)

---

## 주의사항

- `np.fromfile()` 방식으로 이미지 로드 중 — **한글 경로 지원**을 위한 것이므로 `cv2.imread()`로 바꾸지 말 것
- 같은 이유로 mediapipe 모델도 `model_asset_path`(경로) 대신 `model_asset_buffer`(바이트)로 로드 — 경로 방식으로 되돌리지 말 것
- `analyze_photo()`가 score=0.0, hash=None (exposure/composition도 0.0) 반환 시 → 파일을 읽지 못한 것 (손상된 파일 또는 미지원 형식)
- `face_landmarker.task`가 없거나 mediapipe 미설치면 눈 감김 점수는 항상 None → 눈 감김 탈락 0장(나머지 정상)
- `find_duplicates()`는 O(n²) 탐색이지만 순수 정수 비교라 7000장에도 수십 초 수준 — 진짜 병목은 이미지 I/O였고 `analyze_photo()` 통합으로 해소됨
- HEIC 형식 미지원 (현재 JPG/JPEG 카메라 기준). 필요 시 `pillow-heif` 추가 설치 후 `supported_extensions`에 `.heic` 추가
