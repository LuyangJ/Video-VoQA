import json
import os
from typing import Dict, Iterable, List

from .utils import build_choices


DATA_LIST = {
    "count": ("4_count.json", "4_count"),
    "ego": ("3_ego.json", "3_ego"),
    "needle": ("2_needle.json", "2_needle"),
    "order": ("5_order.json", "5_order"),
    "plotQA": ("1_plotQA.json", "1_plotQA"),
    "anomaly_reco": ("6_anomaly_reco.json", "6_anomaly_reco"),
    "topic_reasoning": ("7_topic_reasoning.json", "7_topic_reasoning"),
}


def _answer_letter(options: List[str], answer: str) -> str:
    for idx, opt in enumerate(options):
        if opt == answer:
            return chr(ord("A") + idx)
    return "A"


def load_mlvu(question_dir: str, video_root: str) -> Iterable[Dict]:
    for task_type, (json_name, video_subdir) in DATA_LIST.items():
        json_path = os.path.join(question_dir, json_name)
        if not os.path.exists(json_path):
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        for item in data_list:
            question = item.get("question", "")
            candidates = item.get("candidates", [])
            answer = item.get("answer", "")
            video_name = item.get("video", "")
            if not question or not candidates or not video_name:
                continue
            answer_letter = _answer_letter(candidates, answer)
            options = [f"({chr(ord('A') + idx)}) {c}" for idx, c in enumerate(candidates)]
            all_choices, index2ans, normalized = build_choices(options)
            video_path = os.path.join(video_root, video_subdir, video_name)
            yield {
                "benchmark": "mlvu",
                "task_type": task_type,
                "data_type": "video",
                "video_path": video_path,
                "question": question,
                "options": options,
                "options_normalized": normalized,
                "all_choices": all_choices,
                "index2ans": index2ans,
                "answer": answer_letter,
            }
