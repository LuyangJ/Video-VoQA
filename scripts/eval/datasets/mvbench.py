import json
import os
from typing import Dict, Iterable, List

from .utils import build_choices


DATA_LIST = {
    "Fine-grained Pose": ("fine_grained_pose.json", "/nturgbd/", "video_avi", False),
    "Episodic Reasoning": ("episodic_reasoning.json", "/tvqa/frames_fps3_hq/", "frame", True),
    "Action Sequence": ("action_sequence.json", "/star/Charades_v1_480/", "video", True),
    "Action Prediction": ("action_prediction.json", "/star/Charades_v1_480/", "video", True),
    "Action Antonym": ("action_antonym.json", "/ssv2_video/", "video_webm", False),
    "Fine-grained Action": ("fine_grained_action.json", "/Moments_in_Time_Raw/videos/", "video", False),
    "Unexpected Action": ("unexpected_action.json", "/FunQA_test/test/", "video", False),
    "Object Existence": ("object_existence.json", "/clevrer/video_validation/", "video", False),
    "Object Interaction": ("object_interaction.json", "/star/Charades_v1_480/", "video", True),
    "Object Shuffle": ("object_shuffle.json", "/perception/videos/", "video", False),
    "Moving Direction": ("moving_direction.json", "/clevrer/video_validation/", "video", False),
    "Action Localization": ("action_localization.json", "/sta/sta_video/", "video", True),
    "Scene Transition": ("scene_transition.json", "/scene_qa/video/", "video", False),
    "Action Count": ("action_count.json", "/perception/videos/", "video", False),
    "Moving Count": ("moving_count.json", "/clevrer/video_validation/", "video", False),
    "Moving Attribute": ("moving_attribute.json", "/clevrer/video_validation/", "video", False),
    "State Change": ("state_change.json", "/perception/videos/", "video", False),
    "Character Order": ("character_order.json", "/perception/videos/", "video", False),
    "Egocentric Navigation": ("egocentric_navigation.json", "/vlnqa/", "video", False),
    "Counterfactual Inference": ("counterfactual_inference.json", "/clevrer/video_validation/", "video", False),
}


def _answer_letter(options: List[str], answer: str) -> str:
    for idx, opt in enumerate(options):
        if opt == answer:
            return chr(ord("A") + idx)
    return "A"


def load_mvbench(question_dir: str, video_root: str) -> Iterable[Dict]:
    for task_type, (json_name, prefix, data_type, _bound) in DATA_LIST.items():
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
            video_path = os.path.join(video_root, prefix.lstrip("/"), video_name)
            yield {
                "benchmark": "mvbench",
                "task_type": task_type,
                "data_type": data_type,
                "video_path": video_path,
                "question": question,
                "options": options,
                "options_normalized": normalized,
                "all_choices": all_choices,
                "index2ans": index2ans,
                "answer": answer_letter,
                "frame_fps": 3,
            }
