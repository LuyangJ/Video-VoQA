# Video-VoQA 数据生成模块

## Video-VoQA 项目简介

### 背景：从 VoQA 扩展到 Video-VoQA

我们此前在 **VoQA（Visual-only Question Answering）** 中验证过：当把“文本问题”改为“问题图像”（只能用视觉读取问题）时，现有多模态模型 zero-shot 性能会出现显著下降，暴露出模型在 **视觉读题 + 指令跟随 + 推理对齐** 方面的能力缺口。

**Video-VoQA** 是 VoQA 在视频场景的自然拓展：真实视频应用里，关键信息与指令经常以画面文字形式出现（字幕/弹幕/UI/路牌/商品卡片等），但主流 VideoQA benchmark 通常直接提供可输入的文本问题，无法评估模型是否具备“读画面文字并用于视频推理”的能力。

### Video-VoQA 的核心定义

* ​**Original（原始评测）**​：输入 = `Video + 文本问题`，模型通过文本理解问题并回答。
* ​**Video-VoQA（视觉问题评测）**​：输入 = `Video′（仅视觉）`，其中问题被渲染为“题目卡片”并注入到视频中；模型只能通过视觉读取问题并回答。

换句话说，Video-VoQA 的目标是系统评测模型的统一能力：

> **视觉读题（OCR-like） + 跨帧视频理解（temporal） + 将题目约束与视频证据对齐（reasoning/grounding）**

### 本项目本阶段要做什么

本阶段只做 ​**数据生成**​（不要求本地跑通评估环境）：

1. 基于 TinyLLaVA-Video 已支持的四个 benchmark（Video-MME / MVBench / MLVU / LVBench），生成对应的 ​**Video-VoQA 测试集版本**​（结构与原 benchmark 兼容，仅替换视频为注入后 mp4）。
2. 基于 llava-video 的训练 jsonl，生成 ​**Video-VoQA 训练集版本**​（jsonl 字段结构不变，仅替换视频路径/命名）。
3. 生成 `manifest.jsonl` 与 `sanity check` 可视化验证结果，确保生成数据正确、可复现。

### 为什么优先采用 Concat / Prefix 两类注入

为了最大程度降低工程复杂度并保持评测公平性，本项目采用两种“对视频内容影响可控”的注入方式：

1. **Concat Card（首要方法）**
   将题目卡片与原视频进行拼接（top/bottom/left/right），​**不遮挡原视频内容**​，非常适合对齐“只改变问题输入形态”的实验设计。
2. **Prefix Card（辅助方法）**
   在视频开头插入题目卡片段，再接原视频，确保模型在观看正文前先读到问题。默认采用“​**视频前 10% 时长**​”的注入规则（并设置 min/max 秒数截断，避免长视频插入过长）。

### 数据版本管理（tag）

所有生成数据使用 `tag` 管理版本，例如：

* `tag=voqa_v1`：默认版本（concat + prefix）
* 后续论文 ablation 通过新增 tag 实现（例如不同卡片尺寸、颜色、位置、prefix 比例等）
  这样可以保证实验可追溯、可复现，也便于对比不同注入参数带来的影响。

### 关键术语

* ​**Card / Question Card**​：包含题干与选项的题目卡片（由 renderer 渲染为图像）。
* ​**Injection Strategy**​：将题目卡片注入视频的方法（concat/prefix 等）。
* ​**Manifest**​：记录每条样本从原视频到新视频的映射与注入参数，用于复现和排错。
* ​**Sanity Check**​：抽样输出源/目标视频首帧截图与统计信息，证明注入正确。


## 0. 本阶段范围与交付目标
### 0.1 范围
本阶段 **只完成数据生成**，不要求 Codex 在本地跑通推理/评估（可能有环境问题）。  
必须保证：
- 生成的数据结构与 TinyLLaVA-Video 原始 benchmark / llava-video 训练数据 **格式兼容**
- 生成的视频注入 **正确、可复现、可视化验证**

### 0.2 交付物
1) **Video-VoQA 测试集（4 个 benchmark）**：Video-MME / MVBench / MLVU / LVBench  
2) **Video-VoQA 训练集（llava-video 178K 训练 jsonl）**：保持 jsonl 结构一致，仅替换视频路径  
3) **注入器实现（concat + prefix）**：concat 为第一方法，支持 4 个方位；prefix 支持“视频前 10%”  
4) **sanity check 脚本**：抽样生成对比截图、统计分辨率/帧数/时长，证明数据生成正确  
5) **manifest 记录文件**：每条样本的源视频与目标视频映射、注入参数、hash，便于复现与排错

---

## 1. 输入依赖与约束（你已明确）
1) TinyLLaVA-Video 完整目录会被放入本项目大目录下；Codex 自行阅读代码定位 eval 部分。  
2) 四个 benchmark 的数据读取方式、文件结构、video path 组织方式，以 TinyLLaVA-Video eval 代码为准。  
3) 注入实现方式不限制（ffmpeg/moviepy/opencv 均可），以“最省事 + 稳定 + 可控”为优先。  
4) 输出视频格式：mp4；默认不保留音频。  
5) 训练数据格式参照 llava-video 原始 jsonl；本阶段不涉及 LLaMAFactory 训练。

---

## 2. 输出目录与 tag 规范（强约束）
所有生成结果必须通过 **tag** 管理版本。

### 2.1 输出根目录
```text
outputs/
  testsets/
    {benchmark_name}/
      tag=voqa_v1/
        ... (尽量保持与原 benchmark 相同的目录结构)
  trainsets/
    llava_video_178k/
      tag=voqa_v1/
        llava_video_178k_voqa.jsonl
        videos/...
  manifests/
    {benchmark_name}/tag=voqa_v1/manifest.jsonl
    llava_video_178k/tag=voqa_v1/manifest.jsonl
  sanity/
    tag=voqa_v1/
      {benchmark_name}/
        sample_{id}_src.png
        sample_{id}_dst.png
      llava_video_178k/
        ...
```

### 2.2 命名规则
- `tag=voqa_v1` 固定作为第一版
- 后续 ablation 用 `tag=voqa_v{n}_xxx`（例如 `tag=voqa_v2_prefix_0.1`、`tag=voqa_v3_concat_right`）

---

## 3. 注入策略（必须实现与 config 化）

> 注：本阶段必须至少实现 **Concat** 与 **Prefix** 两类注入，并支持可扩展参数（未来论文改 config 即可）。

---

### 3.1 注入方法 1：Concat Card（第一方法，优先实现）
**定义**：将题目卡片与原视频做拼接，不遮挡原视频内容。  
**必须支持 4 个方位**：
- `concat_top`：卡片在上，视频在下（建议默认）
- `concat_bottom`
- `concat_left`
- `concat_right`

#### 必须支持的参数（写入 config）
- `concat_position`: `top | bottom | left | right`
- `card_height_ratio`（top/bottom）默认 0.25
- `card_width_ratio`（left/right）默认 0.30
- `bg_color`, `text_color`, `alpha`（可选，concat 通常 alpha=1）
- `border_color`, `border_width`, `padding`, `line_spacing`
- `font_path`（含 fallback）
- `max_lines` / `wrap_width_ratio`（长题换行）
- `seed`（可选：位置微扰/字体微扰）

#### 关键行为约束
- Concat 不改变视频时长：**新视频帧数=原视频帧数**
- 新视频分辨率会改变（高度或宽度增加）：这是预期行为
- 输出 mp4，无音频

---

### 3.2 注入方法 2：Prefix Card（支持“前 10% 时长”）
**定义**：在视频开头插入题目卡片段，然后接原视频。

#### 默认规则（你已拍板）
- `prefix_ratio = 0.10`（视频前 10%）
- 但为了避免长视频插入过长，必须加入 clamp：
  - `min_prefix_sec = 1.0`
  - `max_prefix_sec = 5.0`

最终：
- `prefix_duration = clamp(prefix_ratio * video_duration, min_prefix_sec, max_prefix_sec)`

#### 必须支持的参数
- `prefix_ratio`（默认 0.10）
- `min_prefix_sec`（默认 1.0）
- `max_prefix_sec`（默认 5.0）
- `card_fps`（默认跟随原视频 fps）
- `card_resolution`（默认与原视频同宽高，减少预处理差异）

#### 行为约束
- 新视频时长 = 原时长 + prefix_duration（允许很小误差）
- prefix 段应纯题目卡片内容

---

## 4. 题目卡片渲染（Renderer）规范
无论 concat/prefix，都需统一渲染题目卡片。

### 4.1 输入
- `question_text`
- `options`（若为 MCQ：格式化为 `(A) ... (B) ...`）
- `benchmark_name`（不同 benchmark 可有不同模板，但建议统一）

### 4.2 输出
- `card_image.png`（可缓存）
- 需要可控制：
  - 字体、字号、颜色、背景、边框、圆角
  - 自动换行、长题分页（至少支持换行；分页可作为 TODO）

### 4.3 建议模板（统一，便于论文）
- 标题行：`Q: ...`
- 选项：`(A) ...` ` (B) ...` ` (C) ...` ` (D) ...`
- 关键字可选加粗/颜色（后续 ablation）

---

## 5. 测试集生成（四个 benchmark）

### 5.1 总原则：尽量不改 json，只换视频
为了复用 TinyLLaVA-Video 的原始读取逻辑：
- 首选方案：在 `tag=voqa_v1` 下生成 **同相对路径同文件名** 的 mp4（让原 json 仍指向有效路径）
- 若无法做到（路径强绑定），则复制 json 并仅替换 video path 字段，但不得改动字段含义

### 5.2 数据生成流程（通用）
1) 读取 benchmark 的 sample 列表（由 Codex 从 TinyLLaVA-Video eval 代码中复刻/复用）
2) 对每条 sample：
   - 生成 card image（缓存）
   - 注入生成新视频（concat/prefix）
   - 写入目标目录（保持结构映射）
3) 写入 `manifest.jsonl`

### 5.3 manifest.jsonl（必须）
每条记录至少包含：
- `benchmark`, `split`, `sample_id`
- `video_src`, `video_dst`
- `strategy`（concat/prefix）
- `concat_position` 或 `prefix_duration`
- `render_params`（或 hash）
- `seed`
- `status`（success/fail）+ `error_msg`

---

## 6. 训练集生成（llava-video 178K）

### 6.1 目标（强约束）
- 输出一个新的 jsonl：字段结构与原始 llava-video **完全一致**
- 只替换视频路径到注入后的视频
- 输出目录：`outputs/trainsets/llava_video_178k/tag=voqa_v1/`

### 6.2 默认注入策略（建议）
- 训练集默认用 `concat_top`（读题稳定、不遮挡）
- 可选混合（后续版本再做）：concat + prefix

### 6.3 验收
- 抽样 100 条：
  - jsonl 字段未变（只变 video path）
  - 新视频存在可播放
  - card 清晰可读

---

## 7. 正确性验证（必须交付）
由于不跑评估，正确性靠 sanity check + 可视化证明。

### 7.1 自动 sanity check 脚本（必须）
`scripts/sanity_check_videos.py`：
- 输入：某个输出数据根目录 + 抽样数量 N（默认 20）
- 对每条样本输出：
  - 原视频第一帧截图 `*_src.png`
  - 新视频第一帧截图 `*_dst.png`
- 统计并输出 JSON 报告：
  - 分辨率变化（concat 预期变化）
  - 帧数变化（concat 必须 0 变化；prefix 预期增加）
  - 时长变化
  - 失败样本列表

### 7.2 人工检查清单（写进 README）
- concat 四个方位都正确
- prefix 的 duration 符合 ratio+clamp
- 长题是否溢出（至少不应超出画布）

---

## 8. Checklist（Codex 执行清单 + 验收标准）

### A. 项目搭建
- [ ] 创建输出目录结构（outputs/testsets, outputs/trainsets, outputs/manifests, outputs/sanity）  
  **验收**：目录存在且按 tag 组织

### B. 渲染器 Renderer
- [ ] 实现 `render_card(question, options, render_cfg) -> png_path`  
  **验收**：对短题/长题各 5 条渲染正常，换行不溢出
- [ ] 支持统一模板 `(A)(B)(C)(D)` 格式化  
  **验收**：选项字母清晰可辨

### C. 注入器 Injectors
**Concat**
- [ ] 实现 `inject_concat(video_path, card_png, position, cfg) -> out_mp4`  
  **验收**：top/bottom/left/right 各生成 3 个样本，位置正确  
- [ ] 验证 concat 不改变时长与帧数  
  **验收**：frame_count_dst == frame_count_src（允许 0 偏差）

**Prefix**
- [ ] 实现 `inject_prefix(video_path, card_png, prefix_ratio=0.1, min=1s, max=5s) -> out_mp4`  
  **验收**：短视频与长视频各 3 个样本，prefix 时长符合 clamp  
- [ ] 验证 prefix 会增加时长/帧数  
  **验收**：duration_dst ≈ duration_src + prefix_duration

### D. Benchmark 测试集生成
- [ ] 为 Video-MME 生成 `outputs/testsets/video_mme/tag=voqa_v1/`  
  **验收**：manifest 成功率 ≥ 99%（或输出失败清单）
- [ ] 为 MVBench 生成 `.../mvbench/tag=voqa_v1/`  
  **验收**：同上
- [ ] 为 MLVU 生成 `.../mlvu/tag=voqa_v1/`  
  **验收**：同上
- [ ] 为 LVBench 生成 `.../lvbench/tag=voqa_v1/`  
  **验收**：同上
- [ ] 每个 benchmark 输出对应 `manifest.jsonl`  
  **验收**：manifest 含 src/dst/strategy/params/status/error 字段

### E. 训练集生成
- [ ] 读取 llava-video 原始 jsonl，生成注入后 videos 与新 jsonl  
  **验收**：新 jsonl 字段结构一致，只变 video path
- [ ] 输出 `outputs/trainsets/llava_video_178k/tag=voqa_v1/llava_video_178k_voqa.jsonl`  
  **验收**：抽样 100 条路径可用、视频可播放

### F. Sanity Check 交付
- [ ] 实现 `scripts/sanity_check_videos.py`（支持 benchmark 与 trainset）  
  **验收**：能输出 src/dst 截图与统计报告 JSON
- [ ] 为 4 个 benchmark + trainset 各运行一次 sanity check（N=20）  
  **验收**：截图输出齐全，统计报告无异常；失败样本可定位（路径+错误原因）
