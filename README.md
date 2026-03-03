# Video-VoQA

Video-VoQA 数据生成与评估工具集，支持将问题渲染为题目卡片并注入视频，生成可直接用于 TinyLLaVA-Video 评测的测试集版本。

## 目录结构
- `scripts/`：数据生成与评估脚本
- `video_voqa/`：渲染与注入核心逻辑
- `TinyLLaVA-Video-main/`：上游评测代码（已纳入仓库）
- `README_video_voqa.md`：详细使用说明

## 快速开始
1) 安装依赖
```bash
python -m pip install -r requirements.txt
```

2) 阅读详细说明
```text
README_video_voqa.md
```

## 注意事项
- MVBench 的 `.webm` 需要系统安装 `ffmpeg`。
- 数据集文件不要提交到仓库（已在 `.gitignore` 里忽略）。
