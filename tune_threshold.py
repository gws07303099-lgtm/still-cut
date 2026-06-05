r"""
중복 임계값(duplicate_hash_distance) 자동 튜닝 도구.

PD가 직접 고른 정답 폴더(선별_gold)를 ground truth로 삼아, 여러 임계값을
빠르게 스윕한다. 분석 결과는 filter_photos.analyze_all()이 캐시하므로 첫 실행만
느리고 이후엔 즉시 끝난다.

원본은 읽기/분석만 한다. 파일 이동·삭제·복사 없음.

사용법:
  python tune_threshold.py --input "D:\스틸컷\EP01"
  python tune_threshold.py --input "..." --gold 선별_gold --target-recall 0.95
"""
import argparse
import os
from pathlib import Path

import cv2

from filter_photos import load_config, analyze_all, find_duplicates


def main():
    parser = argparse.ArgumentParser(description="중복 임계값 스윕 (정답셋 대비)")
    parser.add_argument("--input", required=True, help="원본 사진 폴더 경로")
    parser.add_argument(
        "--gold",
        default="선별_gold",
        help="정답(ground truth) 하위 폴더 이름. 파일명 집합으로만 사용",
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.95,
        help="추천 임계값 선정 기준 회수율 (기본 0.95)",
    )
    parser.add_argument(
        "--keep",
        default="1,2,3",
        help="그룹당 유지 장수(keep_per_group) 후보들 (쉼표 구분, 기본 1,2,3)",
    )
    parser.add_argument(
        "--distances",
        default="2,3,4,5,6,7",
        help="시험할 hash distance 후보들 (쉼표 구분, 기본 2~7)",
    )
    parser.add_argument(
        "--exclude",
        default="",
        help="추가로 제외할 하위 폴더 이름들 (쉼표 구분)",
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
    max_peripheral = config["max_peripheral_faces"]
    center_ratio = config["center_zone_ratio"]
    eye_max_faces = config["eye_max_faces"]
    workers = config.get("workers", 0) or min(32, (os.cpu_count() or 4) * 2)
    cv2.setNumThreads(1)

    # 정답 폴더는 처리 대상에서 제외하고 비교용으로만 사용 (중복 그룹 오염 방지)
    exclude_dirs = {"ok", args.gold}
    exclude_dirs.update(d.strip() for d in args.exclude.split(",") if d.strip())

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

    # 정답 파일명 집합 로드
    gold_dir = input_dir / args.gold
    if not gold_dir.is_dir():
        print(f"[오류] 정답 폴더를 찾을 수 없습니다: {gold_dir}")
        return
    gold_names = {
        p.name.lower()
        for p in gold_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    }
    if not gold_names:
        print(f"[오류] 정답 폴더에 사진이 없습니다: {gold_dir}")
        return
    gold_count = len(gold_names)

    print(f"\n총 {total}장 분석 / 정답 {gold_count}장 (병렬 {workers} 스레드)\n")
    print("[1/2] 이미지 분석 중 (캐시 사용)...")
    cache_path = input_dir / "analysis_cache.json"
    scores, hashes, peripherals, _eyes, _exposures, _compositions = analyze_all(
        all_photos, center_ratio, workers, cache_path, eye_max_faces
    )

    # blur/crowd 필터는 config 값으로 고정 → sharp 집합
    blurry = {p for p, s in scores.items() if s < blur_threshold}
    crowd = {p for p, n in peripherals.items() if p not in blurry and n > max_peripheral}
    sharp = [p for p in all_photos if p not in blurry and p not in crowd]
    print(
        f"  → 흐림 {len(blurry)}장 / 주변부 과다 {len(crowd)}장 / 통과 {len(sharp)}장"
    )

    # blur/crowd 단계에서 이미 탈락한 정답 (중복과 무관한 손실)
    survived_names = {p.name.lower() for p in sharp}
    lost_before = sorted(n for n in gold_names if n not in survived_names)

    keep_values = [int(k) for k in args.keep.split(",") if k.strip()]
    dist_values = [int(d) for d in args.distances.split(",") if d.strip()]

    print(
        f"\n[2/2] 그리드 스윕 (keep_per_group {keep_values} × distance {dist_values})\n"
    )
    header = (
        f"{'keep':>4} | {'dist':>4} | {'정답 회수율':>12} | "
        f"{'최종 선택':>8} | {'중복 제거':>8}"
    )
    print(header)
    print("-" * len(header))

    results = []  # (keep, dist, recall, kept_count, dup_removed, surviving_gold)
    for k in keep_values:
        for d in dist_values:
            duplicates = find_duplicates(sharp, scores, hashes, d, k)
            kept = [p for p in sharp if p not in duplicates]
            kept_names = {p.name.lower() for p in kept}
            surviving_gold = len(gold_names & kept_names)
            recall = surviving_gold / gold_count
            results.append((k, d, recall, len(kept), len(duplicates), surviving_gold))
            print(
                f"{k:>4} | {d:>4} | {surviving_gold:>3}/{gold_count} ({recall:5.1%}) | "
                f"{len(kept):>8} | {len(duplicates):>8}"
            )
        print("-" * len(header))

    print()
    if lost_before:
        print(
            f"※ 정답 {len(lost_before)}장은 중복 이전 단계(흐림/주변부)에서 이미 탈락 "
            f"→ 중복 설정으로 회복 불가: {', '.join(lost_before)}"
        )

    # 추천: target-recall 이상 중 '가장 많이 제거(=최종 선택 최소)'한 조합
    eligible = [r for r in results if r[2] >= args.target_recall]
    if eligible:
        best = min(eligible, key=lambda r: r[3])  # 회수율 만족하며 가장 강하게 컬링
        print(
            f"\n[추천] keep_per_group = {best[0]}, duplicate_hash_distance = {best[1]}  "
            f"(회수율 {best[2]:.1%}, 최종 {best[3]}장, 중복 {best[4]}장 제거)"
        )
        print(
            f"  → config.json: keep_per_group={best[0]}, "
            f"duplicate_hash_distance={best[1]} 설정 후 filter_photos.py 재실행 권장"
        )
    else:
        best = max(results, key=lambda r: (r[2], r[3]))
        print(
            f"\n[주의] target-recall {args.target_recall:.0%}를 만족하는 조합이 없습니다."
        )
        print(
            f"  최고 회수율은 keep={best[0]}, dist={best[1]}에서 {best[2]:.1%} "
            f"(최종 {best[3]}장)."
        )
        print(
            "  → 흐림/주변부 단계 손실까지 포함된 한계. blur_threshold/max_peripheral_faces "
            "완화도 함께 검토 필요."
        )


if __name__ == "__main__":
    main()
