import argparse
import bisect
import io
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime

# mediapipe/absl 로그 소음 억제 (import 전에 설정)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import imagehash
from PIL import Image
from tqdm import tqdm

try:
    import mediapipe as mp
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision
except Exception:  # mediapipe 미설치 시 눈 감지 비활성화
    mp = None
    _mp_python = None
    _mp_vision = None

# 눈 감김 감지용 FaceLandmarker 모델 (스크립트와 같은 폴더). 없으면 눈 감지 비활성화
_MODEL_PATH = Path(__file__).parent / "face_landmarker.task"

# CascadeClassifier / FaceLandmarker 모두 스레드 안전하지 않으므로 스레드마다 별도 인스턴스 사용
_tl = threading.local()


def _get_cascade() -> cv2.CascadeClassifier:
    if not hasattr(_tl, 'cascade'):
        _tl.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    return _tl.cascade


def _get_model_buffer() -> bytes | None:
    """모델 파일 바이트를 한 번만 읽어 캐시. 없으면 None.

    한글/공백 경로에서 mediapipe의 model_asset_path(C++ 로더)가 실패하므로
    파이썬에서 직접 읽어 model_asset_buffer로 넘긴다 (np.fromfile 방식과 동일 취지).
    """
    if not hasattr(_get_model_buffer, '_buf'):
        try:
            _get_model_buffer._buf = _MODEL_PATH.read_bytes() if _MODEL_PATH.exists() else None
        except OSError:
            _get_model_buffer._buf = None
    return _get_model_buffer._buf


def _get_landmarker():
    """스레드 로컬 mediapipe FaceLandmarker (모델/패키지 없으면 None)."""
    if _mp_vision is None:
        return None
    buf = _get_model_buffer()
    if buf is None:
        return None
    if not hasattr(_tl, 'landmarker'):
        base = _mp_python.BaseOptions(model_asset_buffer=buf)
        opts = _mp_vision.FaceLandmarkerOptions(
            base_options=base,
            output_face_blendshapes=True,
            num_faces=8,
            running_mode=_mp_vision.RunningMode.IMAGE,
        )
        _tl.landmarker = _mp_vision.FaceLandmarker.create_from_options(opts)
    return _tl.landmarker


def _max_focus_blink(rgb: np.ndarray, cx0: int, cx1: int, eye_max_faces: int) -> float | None:
    """
    중앙(포커스) 영역 얼굴들의 '눈 감김' 정도 중 최댓값을 반환.
    blendshape eyeBlinkLeft/Right 평균(0~1, 클수록 감음)을 얼굴별 점수로 사용한다.
    포커스 얼굴이 1~eye_max_faces명일 때만 판정(앙상블/군중 컷 제외).
    판정 대상 없음/검출 실패/모델 없음 시 None (무죄추정).
    """
    lm = _get_landmarker()
    if lm is None:
        return None
    h_img, w_img = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = lm.detect(mp_img)
    if not res.face_landmarks or not res.face_blendshapes:
        return None

    focus_blinks = []
    for landmarks, blendshapes in zip(res.face_landmarks, res.face_blendshapes):
        nose_x = landmarks[1].x * w_img  # 코끝으로 얼굴 중심 근사
        if not (cx0 <= nose_x <= cx1):
            continue
        cat = {c.category_name: c.score for c in blendshapes}
        blink = (cat.get('eyeBlinkLeft', 0.0) + cat.get('eyeBlinkRight', 0.0)) / 2.0
        focus_blinks.append(blink)

    if not focus_blinks or len(focus_blinks) > eye_max_faces:
        return None
    return max(focus_blinks)


def load_config(config_path: Path) -> dict:
    default = {
        "blur_threshold": 10,
        "duplicate_hash_distance": 12,
        "keep_per_group": 1,
        "max_peripheral_faces": 3,
        "center_zone_ratio": 0.6,
        "eye_blink_threshold": 0.5,
        "eye_max_faces": 3,
        "score_cutoff": 70,
        "score_weights": {"focus": 0.4, "eye": 0.2, "exposure": 0.2, "composition": 0.2},
        "rank_prefix": False,
        "workers": 0,
        "supported_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
    }
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return {**default, **json.load(f)}
    return default


def _face_blur(gray: np.ndarray, faces: np.ndarray) -> float:
    """감지된 얼굴 영역들의 평균 blur 점수."""
    scores = []
    for (x, y, w, h) in faces:
        roi = gray[y:y + h, x:x + w]
        if roi.size > 0:
            scores.append(cv2.Laplacian(roi, cv2.CV_64F).var())
    return float(np.mean(scores)) if scores else 0.0


def _exposure_score(gray: np.ndarray) -> float:
    """
    노출 점수 0~1 (클수록 좋음). 평균 밝기가 중간 대역(0.35~0.65)을 벗어나거나
    섀도/하이라이트가 클리핑(거의 0 또는 255)될수록 감점. 컷 간 비교가 아닌 절대 점수.
    """
    mean_b = float(gray.mean()) / 255.0
    total = gray.size or 1
    clip = float(int((gray < 5).sum()) + int((gray > 250).sum())) / total
    if mean_b < 0.35:
        bright_pen = (0.35 - mean_b) / 0.35
    elif mean_b > 0.65:
        bright_pen = (mean_b - 0.65) / 0.35
    else:
        bright_pen = 0.0
    clip_pen = min(1.0, clip * 5.0)  # 픽셀 20%가 클리핑되면 만점 감점
    return max(0.0, 1.0 - 0.7 * bright_pen - 0.5 * clip_pen)


def _composition_score(faces: np.ndarray, w_img: int, h_img: int) -> float:
    """
    구도 점수 0~1 (클수록 좋음). 가장 큰 얼굴이 가로 중앙에 있고 적정 크기일수록 높음.
    얼굴이 없으면 인물 컷 여부를 알 수 없어 중립값 0.5 반환.
    """
    if len(faces) == 0:
        return 0.5
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_cx = x + w / 2.0
    off = abs(face_cx - w_img / 2.0) / (w_img / 2.0)  # 0=정중앙, 1=가장자리
    pos_score = max(0.0, 1.0 - off)
    area_ratio = (w * h) / float(w_img * h_img)
    if area_ratio < 0.03:        # 너무 작음(멀거나 스쳐 지나간 인물)
        size_score = area_ratio / 0.03
    elif area_ratio > 0.40:      # 너무 큼(잘렸거나 과도한 클로즈업)
        size_score = max(0.0, 1.0 - (area_ratio - 0.40) / 0.40)
    else:
        size_score = 1.0
    return 0.5 * pos_score + 0.5 * size_score


def analyze_photo(
    args: tuple[Path, float, int],
) -> tuple[float, imagehash.ImageHash | None, int, float | None, float, float]:
    """
    이미지를 한 번만 읽어 반환:
      - blur 점수 (중앙 얼굴 영역 기준, 얼굴 없으면 전체 이미지)
      - pHash
      - 주변부(중앙 밖) 얼굴 수
      - 눈 감김 점수 (포커스 얼굴 blendshape 0~1, 클수록 감음. None=판정 안 함)
      - 노출 점수 (0~1, 클수록 좋음)
      - 구도 점수 (0~1, 클수록 좋음)
    뒤 두 값은 종합 랭킹(rank_photos)용 절대 점수다.
    """
    image_path, center_ratio, eye_max_faces = args
    raw = np.fromfile(str(image_path), dtype=np.uint8)

    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        return 0.0, None, 0, None, 0.0, 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    h_img, w_img = gray.shape
    margin = (1.0 - center_ratio) / 2
    cx0 = int(w_img * margin)
    cx1 = int(w_img * (1 - margin))

    # 얼굴 감지 (스레드 로컬 cascade 사용)
    faces = _get_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        peripheral = 0
    else:
        center_faces = [(x, y, w, h) for (x, y, w, h) in faces if cx0 <= x + w // 2 <= cx1]
        peripheral = len(faces) - len(center_faces)

        if center_faces:
            score = _face_blur(gray, np.array(center_faces))
        else:
            # 중앙에 얼굴 없으면 전체 이미지 blur
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 노출/구도 점수 (같은 디코드 바이트 재사용)
    exposure = _exposure_score(gray)
    composition = _composition_score(faces, w_img, h_img)

    # 눈 감김 (FaceLandmarker, RGB 필요)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    eye = _max_focus_blink(rgb, cx0, cx1, eye_max_faces)

    try:
        with Image.open(io.BytesIO(raw.tobytes())) as pil_img:
            h = imagehash.phash(pil_img)
    except Exception:
        h = None

    return score, h, peripheral, eye, exposure, composition


def load_analysis_cache(cache_path: Path) -> dict:
    """경로 → {size, mtime, score, hash, peripheral} 캐시 로드. 없으면 빈 dict."""
    if cache_path.exists():
        try:
            with open(cache_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_analysis_cache(cache_path: Path, cache: dict) -> None:
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except OSError:
        pass


def analyze_all(
    photos: list[Path],
    center_ratio: float,
    workers: int,
    cache_path: Path,
    eye_max_faces: int = 3,
) -> tuple[
    dict[Path, float],
    dict[Path, imagehash.ImageHash | None],
    dict[Path, int],
    dict[Path, float | None],
    dict[Path, float],
    dict[Path, float],
]:
    """
    모든 사진의 (score, hash, peripheral, eye, exposure, composition)을 계산해
    dict 6종으로 반환. 파일 size/mtime이 캐시와 일치하면 분석을 건너뛰고 캐시 값 사용.
    (분석 결과는 duplicate_hash_distance·eye_blink_threshold·score_cutoff·가중치와
     무관하므로 임계값/점수 스윕 시 재사용 가능. center_ratio/eye_max_faces 같은 기하
     설정을 바꾸면 analysis_cache.json을 지우고 재분석할 것.)
    """
    cache = load_analysis_cache(cache_path)

    scores: dict[Path, float] = {}
    hashes: dict[Path, imagehash.ImageHash | None] = {}
    peripherals: dict[Path, int] = {}
    eyes: dict[Path, float | None] = {}
    exposures: dict[Path, float] = {}
    compositions: dict[Path, float] = {}

    # 캐시 적중 / 미적중 분리 (신규 필드 "exposure" 없는 구버전 캐시는 미적중 처리)
    to_analyze: list[Path] = []
    for p in photos:
        key = str(p)
        try:
            st = p.stat()
        except OSError:
            to_analyze.append(p)
            continue
        entry = cache.get(key)
        if (entry and entry.get("size") == st.st_size
                and entry.get("mtime") == st.st_mtime
                and "eye" in entry and "exposure" in entry):
            scores[p] = entry["score"]
            h_str = entry["hash"]
            hashes[p] = imagehash.hex_to_hash(h_str) if h_str else None
            peripherals[p] = entry["peripheral"]
            eyes[p] = entry["eye"]
            exposures[p] = entry["exposure"]
            compositions[p] = entry["composition"]
        else:
            to_analyze.append(p)

    hits = len(photos) - len(to_analyze)
    if hits:
        print(f"  → 캐시 적중 {hits}장 / 새로 분석 {len(to_analyze)}장")

    if to_analyze:
        analyze_args = [(p, center_ratio, eye_max_faces) for p in to_analyze]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = executor.map(analyze_photo, analyze_args)
            for p, (score, h, peri, eye, expo, comp) in zip(
                to_analyze, tqdm(results, total=len(to_analyze), ncols=70)
            ):
                scores[p] = score
                hashes[p] = h
                peripherals[p] = peri
                eyes[p] = eye
                exposures[p] = expo
                compositions[p] = comp
                try:
                    st = p.stat()
                    cache[str(p)] = {
                        "size": st.st_size,
                        "mtime": st.st_mtime,
                        "score": score,
                        "hash": str(h) if h is not None else None,
                        "peripheral": peri,
                        "eye": eye,
                        "exposure": expo,
                        "composition": comp,
                    }
                except OSError:
                    pass
        save_analysis_cache(cache_path, cache)

    return scores, hashes, peripherals, eyes, exposures, compositions


def find_duplicates(
    photos: list[Path],
    scores: dict[Path, float],
    hashes: dict[Path, imagehash.ImageHash | None],
    max_distance: int,
    keep_per_group: int = 1,
) -> set[Path]:
    """
    근접 중복 그룹에서 blur score 상위 keep_per_group장을 남기고 나머지를 탈락시킨다.

    keep_per_group=1 이면 그룹당 가장 선명한 1장만 남기는(기존) 동작.
    값을 키우면 PD가 고른 컷이 그룹 내 '가장 선명한 1장'이 아니어도 살아남을 확률이
    올라간다 (회수율 우선). 한 장면의 연속 촬영 burst는 여전히 N장으로 압축된다.
    """
    rejected = set()
    checked = set()

    for i, a in enumerate(photos):
        if a in rejected or hashes[a] is None:
            continue
        group = [a]
        for b in photos[i + 1:]:
            if b in rejected or hashes[b] is None:
                continue
            if abs(hashes[a] - hashes[b]) <= max_distance:
                group.append(b)
        if len(group) > 1:
            keepers = set(
                sorted(group, key=lambda p: scores[p], reverse=True)[:keep_per_group]
            )
            for p in group:
                if p not in keepers and p not in checked:
                    rejected.add(p)
            checked.update(group)

    return rejected


def rank_photos(
    photos: list[Path],
    scores: dict[Path, float],
    eyes: dict[Path, float | None],
    exposures: dict[Path, float],
    compositions: dict[Path, float],
    weights: dict,
    cutoff: float,
) -> tuple[dict[Path, float], list[Path]]:
    """
    제거 필터(흐림/군중/눈감김/중복)를 통과한 사진들에 0~100 종합 점수를 매기고,
    cutoff 이상만 최종 선택해 반환한다 → (composite, selected).

    - focus(선명도): blur 점수를 이 묶음 내 백분위로 상대 정규화 (이 촬영분 안에서
      잘 나온 순). 컷이 전반적으로 좋아도 하위는 걸러져 '적극적 선별'이 된다.
    - eye/exposure/composition: 0~1 절대 점수를 그대로 사용 (눈 감김은 1-점수).
    가중치 합이 1이라는 가정 하에 100을 곱해 0~100 척도로 만든다.
    """
    n = len(photos)
    if n == 0:
        return {}, []
    blur_sorted = sorted(scores[p] for p in photos)

    def focus_pct(v: float) -> float:
        if n <= 1:
            return 1.0
        lo = bisect.bisect_left(blur_sorted, v)
        hi = bisect.bisect_right(blur_sorted, v)
        return (lo + hi) / 2.0 / n  # 중간순위 백분위 (0~1)

    w_focus = weights.get("focus", 0.4)
    w_eye = weights.get("eye", 0.2)
    w_exp = weights.get("exposure", 0.2)
    w_comp = weights.get("composition", 0.2)

    composite: dict[Path, float] = {}
    for p in photos:
        focus = focus_pct(scores[p])
        eye_open = 1.0 if eyes[p] is None else max(0.0, 1.0 - eyes[p])
        expo = exposures.get(p, 0.5)
        comp = compositions.get(p, 0.5)
        composite[p] = 100.0 * (
            w_focus * focus + w_eye * eye_open + w_exp * expo + w_comp * comp
        )

    selected = [p for p in photos if composite[p] >= cutoff]
    return composite, selected


def main():
    parser = argparse.ArgumentParser(description="스틸컷 사진 자동 필터링")
    parser.add_argument("--input", required=True, help="원본 사진 폴더 경로")
    parser.add_argument(
        "--exclude",
        default="",
        help="제외할 하위 폴더 이름들 (쉼표 구분). 예: A,선별_gold",
    )
    args = parser.parse_args()

    input_dir = Path(args.input).resolve()
    if not input_dir.is_dir():
        print(f"[오류] 폴더를 찾을 수 없습니다: {input_dir}")
        return

    script_dir = Path(__file__).parent
    config = load_config(script_dir / "config.json")
    exts = {e.lower() for e in config["supported_extensions"]}
    blur_threshold = config["blur_threshold"]
    dup_distance = config["duplicate_hash_distance"]
    keep_per_group = config["keep_per_group"]
    max_peripheral = config["max_peripheral_faces"]
    center_ratio = config["center_zone_ratio"]
    eye_blink_threshold = config["eye_blink_threshold"]
    eye_max_faces = config["eye_max_faces"]
    score_cutoff = config["score_cutoff"]
    score_weights = config["score_weights"]
    rank_prefix = config["rank_prefix"]

    workers = config.get("workers", 0) or min(32, (os.cpu_count() or 4) * 2)
    cv2.setNumThreads(1)

    ok_dir = input_dir / "ok"
    ok_dir.mkdir(exist_ok=True)

    # 제외할 폴더 이름 (출력 폴더 ok 는 항상 제외)
    exclude_dirs = {"ok"}
    exclude_dirs.update(d.strip() for d in args.exclude.split(",") if d.strip())

    # 하위 폴더까지 재귀 탐색하되 제외 폴더는 건너뜀
    all_photos = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() in exts:
                all_photos.append(p)
    total = len(all_photos)
    if total == 0:
        print("처리할 사진이 없습니다.")
        return

    print(f"\n총 {total}장 처리 시작 (병렬 {workers} 스레드)\n")

    # 1단계: blur + pHash + 주변부 얼굴 수 + 눈 감김 + 노출 + 구도 동시 계산 (캐시 사용)
    print("[1/4] 이미지 분석 중 (얼굴 감지 + blur + pHash + 눈 감김 + 노출/구도)...")
    cache_path = input_dir / "analysis_cache.json"
    scores, hashes, peripherals, eyes, exposures, compositions = analyze_all(
        all_photos, center_ratio, workers, cache_path, eye_max_faces
    )

    blurry = {p for p, s in scores.items() if s < blur_threshold}
    crowd = {p for p, n in peripherals.items() if p not in blurry and n > max_peripheral}
    eyes_closed = {
        p for p, v in eyes.items()
        if v is not None and v > eye_blink_threshold
        and p not in blurry and p not in crowd
    }
    sharp = [
        p for p in all_photos
        if p not in blurry and p not in crowd and p not in eyes_closed
    ]

    print(
        f"  → 흐린 사진: {len(blurry)}장 / 주변부 인물 과다: {len(crowd)}장 / "
        f"눈 감김: {len(eyes_closed)}장 / 통과: {len(sharp)}장"
    )

    # 2단계: 중복 감지
    print("\n[2/4] 중복 사진 감지 중...")
    duplicates = find_duplicates(sharp, scores, hashes, dup_distance, keep_per_group)
    ok_photos = [p for p in sharp if p not in duplicates]

    print(f"  → 중복 제외: {len(duplicates)}장 / 게이트 통과: {len(ok_photos)}장")

    # 3단계: 종합 점수 랭킹 → cutoff 미만 추가 컬링
    print("\n[3/4] 종합 점수 랭킹 중 (선명도/눈/노출/구도)...")
    composite, selected = rank_photos(
        ok_photos, scores, eyes, exposures, compositions, score_weights, score_cutoff
    )
    selected_set = set(selected)
    low_score = [p for p in ok_photos if p not in selected_set]
    print(
        f"  → 점수 {score_cutoff}점 미만 제외: {len(low_score)}장 / "
        f"최종 선택: {len(selected)}장"
    )

    # 4단계: ok 폴더에 JPG만 복사 (ARW 동반 안 함)
    print(f"\n[4/4] ok 폴더에 복사 중... ({ok_dir})")

    # 재실행 시 이전 선택분이 남아 누적되지 않도록 ok 폴더의 기존 '파일'을 먼저 비운다
    # (ok 는 이 도구가 만들고 관리하는 출력 폴더. 하위 폴더는 건드리지 않음)
    cleared = 0
    for old in ok_dir.iterdir():
        if old.is_file():
            try:
                old.unlink()
                cleared += 1
            except OSError:
                pass
    if cleared:
        print(f"  → 이전 ok 파일 {cleared}장 정리")

    # 서로 다른 하위 폴더에 같은 파일명이 있을 때 덮어쓰기 방지
    name_lock = threading.Lock()
    used_names: set[str] = set()

    def copy_photo(p: Path) -> None:
        with name_lock:
            dest_name = p.name
            if dest_name in used_names:
                parent = p.parent.name
                dest_name = f"{p.stem}__{parent}{p.suffix}"
            used_names.add(dest_name)
        if rank_prefix:  # 탐색기 이름순 정렬 시 잘 나온 순으로 보이게
            dest_name = f"{int(round(composite[p])):03d}_{dest_name}"
        shutil.copy2(p, ok_dir / dest_name)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(copy_photo, selected), total=len(selected), ncols=70))

    weights_str = (
        f"선명도 {score_weights.get('focus', 0.4)} / 눈 {score_weights.get('eye', 0.2)} / "
        f"노출 {score_weights.get('exposure', 0.2)} / 구도 {score_weights.get('composition', 0.2)}"
    )
    report_lines = [
        f"사진 필터링 결과 — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"원본 폴더: {input_dir}",
        "=" * 50,
        f"전체 사진 수:          {total:>6}장",
        f"  흐린 사진 제외:      {len(blurry):>6}장  (얼굴 blur < {blur_threshold})",
        f"  주변부 인물 과다:    {len(crowd):>6}장  (주변부 얼굴 > {max_peripheral}명)",
        f"  눈 감김 제외:        {len(eyes_closed):>6}장  (눈 감김 > {eye_blink_threshold})",
        f"  중복 사진 제외:      {len(duplicates):>6}장  (hash distance ≤ {dup_distance}, 그룹당 {keep_per_group}장 유지)",
        f"  점수 미달 제외:      {len(low_score):>6}장  (종합 점수 < {score_cutoff})",
        f"최종 선택 사진:        {len(selected):>6}장",
        f"  종합 점수 가중치: {weights_str}",
        "=" * 50,
        "",
        "[ 흐린 사진 목록 ]",
        *[f"  {p.name}  (score={scores[p]:.1f})" for p in sorted(blurry, key=lambda x: scores[x])],
        "",
        "[ 주변부 인물 과다 목록 ]",
        *[f"  {p.name}  (주변부 얼굴={peripherals[p]}명)" for p in sorted(crowd, key=lambda x: x.name)],
        "",
        "[ 눈 감김 목록 ]",
        *[f"  {p.name}  (눈 감김={eyes[p]:.2f})" for p in sorted(eyes_closed, key=lambda x: eyes[x], reverse=True)],
        "",
        "[ 중복으로 제외된 사진 목록 ]",
        *[f"  {p.name}  (score={scores[p]:.1f})" for p in sorted(duplicates, key=lambda x: x.name)],
        "",
        f"[ 점수 미달로 제외된 사진 목록 (< {score_cutoff}) ]",
        *[f"  {p.name}  (종합={composite[p]:.1f})" for p in sorted(low_score, key=lambda x: composite[x])],
        "",
        "[ 최종 선택 (종합 점수 내림차순) ]",
        *[f"  {p.name}  (종합={composite[p]:.1f})" for p in sorted(selected, key=lambda x: composite[x], reverse=True)],
    ]

    report_path = input_dir / "result_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"\n완료!")
    print(f"  선택된 사진 {len(selected)}장 → {ok_dir}")
    print(f"  결과 리포트 → {report_path}")


if __name__ == "__main__":
    main()
