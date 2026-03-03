from typing import Dict, List

from .base import ModelAdapter


def _format_prompt(question: str, options: List[str]) -> str:
    options_text = "\n".join(options)
    prompt = "<image>\n" + question + "\n" + options_text
    prompt += "\nAnswer with the option's letter from the given choices directly."
    return prompt


class LLaMAFactoryAdapter(ModelAdapter):
    """Template adapter for local Python inference (LLaMAFactory-like)."""

    def load(self) -> None:
        # TODO: initialize your model/pipeline here
        # Example:
        # from llamafactory import ChatModel
        # self.model = ChatModel.from_pretrained(self.args.model_path, ...)
        raise NotImplementedError("Implement LLaMAFactoryAdapter.load")

    def generate(self, sample: Dict) -> str:
        # TODO: map sample to your model input format.
        # sample contains: video_path, question, options, data_type, task_type, benchmark
        prompt = _format_prompt(sample["question"], sample["options"])
        # Example:
        # return self.model.chat(video=sample["video_path"], prompt=prompt)
        raise NotImplementedError("Implement LLaMAFactoryAdapter.generate")
