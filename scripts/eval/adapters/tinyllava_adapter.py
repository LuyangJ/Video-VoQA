import os
from typing import Dict, List

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image

from tinyllava.data import EncodedVideo, TextPreprocess, VideoPreprocess
from tinyllava.model import load_pretrained_model
from tinyllava.utils import Message, disable_torch_init

from .base import ModelAdapter


def _format_prompt(question: str, options: List[str]) -> str:
    options_text = "\n".join(options)
    prompt = "<image>\n" + question + "\n" + options_text
    prompt += "\nAnswer with the option's letter from the given choices directly."
    return prompt


class TinyLLaVAAdapter(ModelAdapter):
    def load(self) -> None:
        disable_torch_init()
        model_path = os.path.expanduser(self.args.model_path)
        model, tokenizer, image_processor, _context_len = load_pretrained_model(model_path)
        model.to(device="cuda")
        self.model = model
        self.text_processor = TextPreprocess(tokenizer, self.args.conv_mode)
        self.video_processor = VideoPreprocess(image_processor, model.config)
        self.tokenizer = tokenizer
        self.num_frames = self.args.num_frame
        self.max_num_frames = self.args.max_frame

    def _get_index(self, bound, fps, max_frame, first_idx=0, num_frame=16):
        if bound:
            start, end = bound[0], bound[1]
        else:
            start, end = -100000, 100000
        start_idx = max(first_idx, round(start * fps))
        end_idx = min(round(end * fps), max_frame)
        seg_size = float(end_idx - start_idx) / num_frame
        frame_indices = np.array(
            [int(start_idx + (seg_size / 2) + np.round(seg_size * idx)) for idx in range(num_frame)]
        )
        return frame_indices

    def _read_video(self, video_path, bound=None):
        video = EncodedVideo.from_path(video_path, decoder="decord", decode_audio=False)
        duration = video.duration
        video_data = video.get_clip(start_sec=0.0, end_sec=duration)["video"].permute(1, 0, 2, 3)

        total_frames = video_data.shape[0]
        if self.num_frames > 0:
            frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        else:
            num_frames_to_extract = min(self.max_num_frames, max(1, int(duration)))
            frame_indices = np.linspace(0, total_frames - 1, num_frames_to_extract, dtype=int)

        video_data = video_data[frame_indices]
        videos = [self.video_processor(frame) for frame in video_data]
        return torch.stack(videos).unsqueeze(dim=0)

    def _read_video_avi(self, video_path, bound=None):
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        max_frame = len(vr) - 1
        fps = float(vr.get_avg_fps())
        duration = len(vr) / fps
        if self.num_frames > 0:
            num_frames_to_extract = self.num_frames
        else:
            num_frames_to_extract = min(self.max_num_frames, max(1, int(duration)))
        frame_indices = self._get_index(bound, fps, max_frame, first_idx=0, num_frame=num_frames_to_extract)
        images_group = []
        for frame_index in frame_indices:
            img = torch.tensor(vr[frame_index].asnumpy())
            img = self.video_processor(img)
            images_group.append(img)
        return torch.stack(images_group).unsqueeze(0)

    def _read_video_webm(self, video_path, bound=None):
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        max_frame = len(vr) - 1
        fps = float(vr.get_avg_fps())
        duration = len(vr) / fps
        if self.num_frames > 0:
            num_frames_to_extract = self.num_frames
        else:
            num_frames_to_extract = min(self.max_num_frames, max(1, int(duration)))
        frame_indices = self._get_index(bound, fps, max_frame, first_idx=0, num_frame=num_frames_to_extract)
        images_group = []
        for frame_index in frame_indices:
            img = vr[frame_index]
            img = self.video_processor(img)
            images_group.append(img)
        return torch.stack(images_group).unsqueeze(0)

    def _read_frame(self, video_path, bound=None, fps=3):
        max_frame = len(os.listdir(video_path))
        duration = max_frame / fps
        if self.num_frames > 0:
            num_frames_to_extract = self.num_frames
        else:
            num_frames_to_extract = min(self.max_num_frames, max(1, int(duration)))
        frame_indices = self._get_index(bound, fps, max_frame, first_idx=1, num_frame=num_frames_to_extract)
        images_group = []
        for frame_index in frame_indices:
            img = Image.open(os.path.join(video_path, f"{frame_index:05d}.jpg")).convert("RGB")
            img = self.video_processor(img)
            images_group.append(img)
        return torch.stack(images_group).unsqueeze(0)

    def _build_video_tensor(self, sample: Dict) -> torch.Tensor:
        from tinyllava.eval import eval_videomme, eval_mlvu

        video_path = sample["video_path"]
        data_type = sample.get("data_type", "video")
        if sample["benchmark"] == "mvbench":
            if data_type == "frame":
                return self._read_frame(video_path, bound=None, fps=sample.get("frame_fps", 3))
            if data_type == "video_webm":
                return self._read_video_webm(video_path, bound=None)
            if data_type == "video_avi":
                return self._read_video_avi(video_path, bound=None)
            return self._read_video(video_path, bound=None)

        if sample["benchmark"] == "videomme":
            frames = eval_videomme.get_video_frames(video_path, self.args.num_frame, self.args.max_frame)
        else:
            frames = eval_mlvu.get_video_frames(video_path, self.args.num_frame, self.args.max_frame)
        video_tensor = torch.stack([self.video_processor(frame) for frame in frames])
        return video_tensor.unsqueeze(dim=0)

    def generate(self, sample: Dict) -> str:
        prompt = _format_prompt(sample["question"], sample["options"])
        msg = Message()
        msg.add_message(prompt)
        result = self.text_processor(msg.messages, mode="eval")
        input_ids = result["input_ids"].unsqueeze(0).cuda()

        video_tensor = self._build_video_tensor(sample)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=None,
                video=video_tensor,
                do_sample=True if self.args.temperature > 0 else False,
                temperature=self.args.temperature,
                num_beams=self.args.num_beams,
                max_new_tokens=1024,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
