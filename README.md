# RecFit

RecFit 是一个用于将高保真录音精确对齐到视频时间线的 Python 工具，提供 CLI 和桌面 GUI 两种使用方式。

它会完成以下工作：

- 从视频中提取参考音频。
- 估计录音相对视频的起始偏移。
- 当视频较长时，额外估计并抑制相机与录音设备之间的线性时钟漂移。
- 按视频时长裁剪录音，并在视频比录音更早开始时自动补前置静音。
- 输出无损 PCM 文件；如果输入是浮点格式，会尽量保持浮点输出。

## 前置条件

- 已安装 [uv](https://docs.astral.sh/uv/)
- 已安装 `ffmpeg` 和 `ffprobe`，并且在 `PATH` 中可用

## 安装

### 使用 uv

```powershell
uv sync
```

如需启用可选的 GPU 匹配路径，可安装 `gpu` 额外依赖。脚本只会在检测到支持 CUDA 的 PyTorch 时自动使用 GPU。

```powershell
uv sync --extra gpu
```

### 使用 pip

本地源码安装：

```powershell
python -m pip install .
```

开发模式安装：

```powershell
python -m pip install -e .
```

如需启用可选 GPU 依赖：

```powershell
python -m pip install ".[gpu]"
```

说明：

- `ffmpeg` 和 `ffprobe` 仍然需要单独安装，并加入 `PATH`。
- GUI 基于标准库 `tkinter`。Windows 上通常默认可用；Linux 若缺失，请先安装系统包，例如 `python3-tk`。

## GUI 用法

安装完成后可直接启动桌面界面：

```powershell
recfit-gui
```

也可以用模块方式启动：

```powershell
python -m recfit.gui
```

GUI 支持：

- 选择视频文件、录音文件和输出文件。
- 输出文件默认跟随视频文件名；在自动模式下切换视频时会自动刷新。
- 提供“恢复自动”按钮，可从手动输出路径切回自动命名。
- 调整锚点、漂移、精修等核心参数。
- 直接查看运行日志。
- 在处理过程中取消任务。

如果输出文件留空，CLI 会自动用视频文件名生成输出路径，并自动决定 `.wav` 或 `.w64` 容器格式。

## CLI 用法

```powershell
uv run recfit input_video.mp4 input_recording.wav -o aligned_recording.wav
```

常用参数：

- `--anchor-duration 30`：用于粗匹配和精修的锚点窗口长度，单位秒。
- `--drift-threshold-minutes 20`：视频时长超过该阈值时启用漂移校正。
- `--drift-anchor-duration 8`：长录制场景下，用于末尾漂移估计的尾锚长度，单位秒。
- `--drift-search-window 5`：长录制场景下，末尾漂移匹配的搜索范围，单位秒。
- `--refine-margin 2`：粗匹配后，精修阶段在候选点两侧继续搜索的范围，单位秒。
- `--disable-gpu`：即使检测到 CUDA，也强制使用 CPU。
- `--keep-temp`：保留临时参考文件，便于排查匹配问题。

示例：

```powershell
uv run recfit concert.mp4 recorder_float.wav -o recorder_aligned.w64
```

如果是短视频且不需要漂移校正：

```powershell
uv run recfit clip.mp4 recorder.wav --drift-threshold-minutes 999
```

## 输出与对齐规则

- 输出长度始终与视频时长一致。
- 如果录音更早开始，工具会从录音中裁掉前导部分。
- 如果视频更早开始，工具会在输出开头补静音以保证时间线对齐。
- 对于长录音，工具会通过头尾两个锚点估计线性漂移，并用极小幅度的时间拉伸把录音贴合回视频时间线。
- 对于短视频，脚本会自动缩短有效锚点，避免默认长锚点覆盖整段素材而影响负偏移场景的匹配。

默认输出路径为视频文件同目录下的 `*_aligned.wav`；当估算出的输出体积可能超过 WAV 容器限制时，会自动改为 `*_aligned.w64`。

## 实现说明

- 粗匹配：先把视频和录音都降采样为单声道浮点参考文件，再做多频带归一化相关匹配。
- 精修：围绕粗匹配结果提取更高采样率的小窗口，再做波形级归一化相关，提升起始点精度。
- 漂移抑制：当视频时长超过阈值时，在视频尾部用更短的专用尾锚重复一次匹配，估计全程线性漂移并在最终导出时补偿。
- 导出：使用 `ffmpeg` 生成最终文件，保证输出时长严格等于视频时长，并尽量保持原始 PCM 精度。

## 已验证命令

```powershell
uv run recfit --help
```

```powershell
python -m pip install -e .
```