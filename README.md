# Audio-Visual SFT Annotator

为 OmniLLM Token Compression 研究生成英文音视频问答。MiniCPM-o-4.5 分别记录画面和声音，结合原始标注起草问题，再隐藏参考信息重新作答。Qwen2.5-Omni-7B Thinker 以文本方式检查两份答案的一致性和证据支持程度。四选一题还要通过两种选项顺序的音视频复答。

**目标为平均每片 5 题，全局 70% 开放题、30% 四选一。** 保留视觉理解、听觉理解和同时发生的音画关联。默认排除计数、事件先后、片头片尾等问题。生成器不执行时序专项推理，也不预留时序配额。

[流程、评分方法与历史筛选统计](docs/pipeline.md) · [英文提示模板](docs/prompts.md) · [调度入口](pipeline/scheduler.py)

## 环境

使用 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU。每个 GPU 进程会同时加载两个模型。仓库只提供代码、文档与测试，媒体、标注索引和模型权重均从本地读取。

先在独立环境中安装与机器 CUDA 环境匹配的 PyTorch。项目使用 PyTorch 2.9.1、torchvision 0.24.1、torchaudio 2.9.1，模型代码依赖 Transformers 4.51.0 和 tokenizers 0.21.4。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

使用可信的本地 MiniCPM-o-4.5 模型目录，加载器会执行目录内的自定义模型代码。Qwen 目录需包含配置、分词器和分片 `model-*.safetensors`。每次运行均使用独立的工作目录。

## 输入约定

使用 UTF-8 JSONL，每行对应一条已配好音轨的视频。已有的 5,000 条视频索引可以直接作为 `AV_MANIFEST`。也支持以 `.json` 结尾的对象数组。

| 字段 | 约定 |
| --- | --- |
| `video_path` | 本地绝对路径或相对于索引文件的路径 |
| `dataset` | 下表之一 |
| `duration_sec` | 视频时长，单位秒。可选预筛工具会重新测量 |
| `original_annotations` | 非空的原始标注对象数组，结构见下表 |
| `id`、`sha256` | 可选，缺失时根据视频文件生成。已提供的哈希应与文件相符 |
| `source_video_id`、`bucket` | 可选，预筛时按来源去重，补题失败时从相同分组选择备用视频 |

| 来源 | 读取的原始标注字段 |
| --- | --- |
| AVCap-Dataset | `[0].metadata.gt_caption` |
| OmniCap-IF-54K | 前三项的 `messages[1].content` |
| AVQA | `[0].question_text` 和 `[0].answer_text` |
| AVSBench | `[0].a_obj`，使用已重建的 1 FPS 音视频 |

输入前完成数据集下载、解压、训练集划分、评测集排除和原始标注关联。AVSBench 需预先将原始录音和图像帧合成视频。请使用视频索引，已导出的逐题 SFT 文件不能充当视频索引。

### 可选的媒体预筛

已有筛选好的视频索引时可跳过本节。对已关联标注的训练候选，以下命令会完整解码、检查音画时长和有效性、执行多级去重，并按历史批次的时长档与来源配额抽样。需要系统 FFmpeg 或通过 `FFMPEG` 指定可执行文件。目标目录应为新目录。

```bash
python pipeline/screen.py /path/to/candidates.jsonl /path/to/screened --quota-5000
```

省略 `--quota-5000` 时保留各来源时长档内通过筛选的全部候选。输出为 `sample.jsonl` 和 `reserve.jsonl`。后者可通过 `AV_RESERVE` 指定。

## 启动与恢复

将以下路径替换为本地资源位置，在仓库根目录运行。首次试跑建议用少量视频和一张卡。

```bash
export MINICPM_DIR=/path/to/MiniCPM-o-4_5
export QWEN_DIR=/path/to/Qwen2.5-Omni-7B
export AV_MANIFEST=/path/to/sample.jsonl
export AV_RUN_DIR=/path/to/runs/experiment01
export AV_GPUS=0
python pipeline/scheduler.py
```

使用八张卡时设置 `AV_GPUS=0,1,2,3,4,5,6,7`。调度器按视频时长分配任务，逐片写入检查点。中断后使用相同配置和目录重新运行。输入清单变更时会拒绝沿用旧检查点。更换权重、提示或筛选规则时也应使用新目录。保留 Python 默认断言，避免以 `-O` 模式运行。

每批目标总量为视频数乘以 5，选择题数量按总量乘以 0.30 取整。最多自动补题六轮。可用候选、选择题或视频覆盖不足时，任务报告失败。查看 `state/gpu*.log` 和 `output/progress.json` 定位原因。

## 输出与校验

仅在 `output/progress.json` 中的 `phase` 为 `complete` 且 `export_checks` 为 `passed` 后使用训练文件。

- `output/sft.jsonl` 每行一对英文 QA，使用 `videos` 和 `messages` 字段。
- `output/videos.jsonl` 按视频聚合。审核依据、逐题评分和耗时见同目录的 `audit.jsonl`、`review.csv`、`timings.csv` 和 `summary.json`。
- 使用相同的 `AV_RUN_DIR` 运行 `python pipeline/verify_export.py` 可复查导出。自动校验无法替代对音视频事实的抽检。

## 维护与历史数据

- 修改生成或验证提示后，运行 `python pipeline/prompts.py` 更新英文提示文档。
- `python pipeline/filter_existing.py /path/to/legacy-export` 只用于过滤旧版 25,000 条带时序标签的数据，要求旧目录含 `sft.jsonl` 和 `review.csv`。结果写入其下的 `regular_subset/`，不参与新任务调度。
- 仓库采用文件白名单，默认忽略运行目录、媒体、索引、审核日志、权重和本地环境配置。
