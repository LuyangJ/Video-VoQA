import json
import os
from collections import defaultdict
from typing import Dict, Iterable

from datasets import load_mvbench, load_mlvu, load_videomme
from datasets.utils import parse_multi_choice_response


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _iter_samples(args) -> Iterable[Dict]:
    if args.benchmark == "videomme":
        return load_videomme(args.question_file, args.duration, args.num_chunks, args.chunk_idx)
    if args.benchmark == "mvbench":
        return load_mvbench(args.question_file, args.image_folder)
    if args.benchmark == "mlvu":
        return load_mlvu(args.question_file, args.video_folder)
    raise ValueError(f"Unknown benchmark: {args.benchmark}")


def _resolve_video_path(sample: Dict, args) -> str:
    if sample["benchmark"] == "videomme":
        return os.path.join(args.image_folder, f"{sample['video_id']}.mp4")
    return sample["video_path"]


def eval_with_adapter(adapter, args) -> Dict:
    adapter.load()

    correct = 0
    total = 0
    acc_dict = defaultdict(lambda: [0, 0])
    res_list = []

    for sample in adapter.iter_samples(_iter_samples(args)):
        sample["video_path"] = _resolve_video_path(sample, args)
        response = adapter.generate(sample)
        pred = parse_multi_choice_response(response, sample["all_choices"], sample["index2ans"])
        gt = sample["answer"]

        res_list.append({
            "sample_id": sample.get("sample_id"),
            "task_type": sample.get("task_type"),
            "pred": pred,
            "gt": gt,
        })

        total += 1
        task_type = sample.get("task_type", "all")
        acc_dict[task_type][1] += 1
        if pred == gt:
            correct += 1
            acc_dict[task_type][0] += 1

    final_res = {k: (v[0] / v[1] * 100 if v[1] else 0.0) for k, v in acc_dict.items()}
    final_res["Avg"] = correct / total * 100 if total else 0.0

    report = {
        "final_res": final_res,
        "acc_dict": acc_dict,
        "res_list": res_list,
    }

    _ensure_dir(args.answers_file)
    with open(args.answers_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=True, indent=2)

    return report
