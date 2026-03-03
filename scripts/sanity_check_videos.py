import argparse
import json
import os
import random
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from video_voqa.injector import get_video_meta, read_first_frame


def _load_manifest(path: str):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    records = [r for r in _load_manifest(args.manifest) if r.get("status") == "success"]
    random.shuffle(records)
    records = records[: args.limit]

    os.makedirs(args.output_dir, exist_ok=True)

    stats = []
    failures = []

    for idx, rec in enumerate(records):
        try:
            src = rec["video_src"]
            dst = rec["video_dst"]
            src_img = read_first_frame(src)
            dst_img = read_first_frame(dst)
            src_img.save(os.path.join(args.output_dir, f"sample_{idx}_src.png"))
            dst_img.save(os.path.join(args.output_dir, f"sample_{idx}_dst.png"))

            src_meta = get_video_meta(src)
            dst_meta = get_video_meta(dst)
            stats.append({
                "sample_id": rec.get("sample_id"),
                "strategy": rec.get("strategy"),
                "concat_position": rec.get("concat_position"),
                "prefix_duration": rec.get("prefix_duration"),
                "src": src_meta,
                "dst": dst_meta,
            })
        except Exception as exc:
            failures.append({"sample_id": rec.get("sample_id"), "error": str(exc)})

    report = {
        "total": len(records),
        "failures": failures,
        "stats": stats,
    }
    with open(os.path.join(args.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=True, indent=2)


if __name__ == "__main__":
    main()
