from typing import Dict, Iterable, List

import pandas as pd

from .utils import build_choices


def _get_chunk(lst: List[Dict], num_chunks: int, chunk_idx: int) -> List[Dict]:
    if num_chunks <= 1:
        return lst
    chunk_size = (len(lst) + num_chunks - 1) // num_chunks
    start = chunk_idx * chunk_size
    end = start + chunk_size
    return lst[start:end]


def load_videomme(question_file: str, duration: str, num_chunks: int, chunk_idx: int) -> Iterable[Dict]:
    df = pd.read_parquet(question_file)
    df = df[df["duration"] == duration]
    records = df.to_dict(orient="records")
    records = _get_chunk(records, num_chunks, chunk_idx)

    for row in records:
        options = list(row.get("options", []))
        all_choices, index2ans, normalized = build_choices(options)
        yield {
            "benchmark": "videomme",
            "sample_id": row.get("question_id"),
            "video_id": row.get("videoID"),
            "question": row.get("question", ""),
            "options": options,
            "options_normalized": normalized,
            "all_choices": all_choices,
            "index2ans": index2ans,
            "answer": row.get("answer"),
        }
