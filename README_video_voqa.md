# Video-VoQA Data Generation Notes

## Dependencies
Install Python deps:
```bash
python -m pip install -r requirements.txt
```

System dependency (required for `.webm` output):
- `ffmpeg` must be installed and available in PATH.
  - MVBench contains `.webm` videos (e.g., `ssv2_video`).
  - The injector will auto-use `ffmpeg` for `.webm` outputs.
  - If `ffmpeg` is missing, `.webm` generation will fail.

## Scripts
- `scripts/unpack_videomme.sh`: unzip Video-MME chunks into a writable folder.
- `scripts/unpack_mvbench.sh`: unzip MVBench video zips into a writable folder.
- `scripts/run_voqa_pipeline.sh`: unified entry for unpack/generate per dataset.
- `scripts/generate_videomme_voqa.py`: Video-MME generator.
- `scripts/generate_mvbench_voqa.py`: MVBench generator (supports frame and webm).
- `scripts/generate_mlvu_voqa.py`: MLVU generator.
- `scripts/sanity_check_videos.py`: sample screenshots + stats report.

## Output structure
Outputs follow the spec under `outputs/` with `tag=...`.

## Strategies and tunable parameters
Supported strategies:
- `concat`: concatenate question card with the original content (no occlusion).
- `prefix`: insert a question-card segment before the original content.

Common parameters:
- `--tag`: output version tag, e.g., `voqa_v1`.
- `--strategy`: `concat` or `prefix`.
- `--concat-position`: `top|bottom|left|right` (used by `concat`).
- `--font-size`: default 32 (increase for readability).
- `--font-path`: optional font file path.

Injection config (defaults in scripts, adjust by editing or extending flags):
- `card_height_ratio` (concat top/bottom): default 0.25.
- `card_width_ratio` (concat left/right): default 0.30.
- `prefix_ratio`: default 0.10.
- `min_prefix_sec`: default 1.0.
- `max_prefix_sec`: default 5.0.

MVBench frame tasks:
- `--allow-frame`: enable frame-based tasks.
- `--frame-fps`: frame rate used to compute prefix frames, default 3.0.

## MVBench note
For frame-based MVBench tasks (`data_type == frame`), use `--allow-frame`.
Prefix mode for frames inserts card frames before the original frame sequence.

## Dataset commands
### Video-MME
1) Unpack videos to a writable folder:
```bash
bash scripts/run_voqa_pipeline.sh videomme unpack \
  datasets/eval/Video-MME \
  datasets/eval/Video-MME_unpacked
```

2) Generate Video-VoQA videos:
```bash
bash scripts/run_voqa_pipeline.sh videomme generate \
  --question-file datasets/eval/Video-MME/videomme/test-00000-of-00001.parquet \
  --video-dir datasets/eval/Video-MME_unpacked/data \
  --output-root outputs \
  --tag voqa_v1 \
  --strategy concat \
  --concat-position top
```

### MVBench
1) Unpack videos to a writable folder:
```bash
bash scripts/run_voqa_pipeline.sh mvbench unpack \
  datasets/eval/MVBench/video \
  datasets/eval/MVBench_unpacked/video
```

2) Generate Video-VoQA videos (video tasks only):
```bash
bash scripts/run_voqa_pipeline.sh mvbench generate \
  --mvbench-root datasets/eval/MVBench \
  --video-root datasets/eval/MVBench_unpacked/video \
  --output-root outputs \
  --tag voqa_v1 \
  --strategy concat \
  --concat-position top
```

3) Include frame-based tasks:
```bash
bash scripts/run_voqa_pipeline.sh mvbench generate \
  --mvbench-root datasets/eval/MVBench \
  --video-root datasets/eval/MVBench_unpacked/video \
  --output-root outputs \
  --tag voqa_v1 \
  --strategy concat \
  --concat-position top \
  --allow-frame
```

### MLVU
Generate Video-VoQA videos:
```bash
bash scripts/run_voqa_pipeline.sh mlvu generate \
  --mlvu-root datasets/eval/MLVU/MLVU \
  --output-root outputs \
  --tag voqa_v1 \
  --strategy concat \
  --concat-position top
```
