from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm

try:
    import torch
    import torch.nn.functional as torch_functional
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    torch_functional = None


class RecFitError(RuntimeError):
    pass


class FFmpegError(RecFitError):
    pass


class AlignmentError(RecFitError):
    pass


@dataclass(slots=True)
class AudioStreamInfo:
    path: Path
    duration: float
    sample_rate: int
    channels: int
    sample_fmt: str | None
    codec_name: str | None
    channel_layout: str | None


@dataclass(slots=True)
class FeatureBundle:
    values: np.ndarray
    hop_seconds: float
    energy: np.ndarray


@dataclass(slots=True)
class MatchResult:
    start_seconds: float
    score: float


@dataclass(slots=True)
class DriftScenario:
    start_match: MatchResult
    end_match: MatchResult
    stretch_ratio: float
    drift_seconds: float
    combined_score: float


PCM_CODEC_BY_SAMPLE_FMT = {
    "u8": "pcm_u8",
    "u8p": "pcm_u8",
    "s16": "pcm_s16le",
    "s16p": "pcm_s16le",
    "s24": "pcm_s24le",
    "s24p": "pcm_s24le",
    "s32": "pcm_s32le",
    "s32p": "pcm_s32le",
    "flt": "pcm_f32le",
    "fltp": "pcm_f32le",
    "dbl": "pcm_f64le",
    "dblp": "pcm_f64le",
}

BYTES_BY_CODEC = {
    "pcm_u8": 1,
    "pcm_s16le": 2,
    "pcm_s24le": 3,
    "pcm_s32le": 4,
    "pcm_f32le": 4,
    "pcm_f64le": 8,
}


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Align a recorder audio file to the timeline of a video file.",
    )
    parser.add_argument("video", type=Path, help="Input video with reference audio")
    parser.add_argument("recording", type=Path, help="Input high-fidelity recording")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file path. Defaults to <recording>_aligned.wav or .w64.",
    )
    parser.add_argument(
        "--reference-rate",
        type=int,
        default=4000,
        help="Sample rate used for coarse alignment references. Default: 4000",
    )
    parser.add_argument(
        "--refine-rate",
        type=int,
        default=16000,
        help="Sample rate used for precision refinement windows. Default: 16000",
    )
    parser.add_argument(
        "--anchor-duration",
        type=positive_float,
        default=30.0,
        help="Length in seconds of the anchor window used for matching. Default: 30",
    )
    parser.add_argument(
        "--refine-margin",
        type=positive_float,
        default=2.0,
        help="Seconds searched around the coarse estimate during precision refinement. Default: 2",
    )
    parser.add_argument(
        "--drift-threshold-minutes",
        type=positive_float,
        default=20.0,
        help="Only estimate and compensate clock drift above this video length. Default: 20",
    )
    parser.add_argument(
        "--drift-search-window",
        type=positive_float,
        default=5.0,
        help="Seconds searched around the expected tail match when drift compensation is enabled. Default: 5",
    )
    parser.add_argument(
        "--drift-anchor-duration",
        type=positive_float,
        default=8.0,
        help="Anchor duration in seconds used for tail drift estimation. Shorter windows are more sensitive to subtle clock drift. Default: 8",
    )
    parser.add_argument(
        "--min-correlation",
        type=non_negative_float,
        default=0.08,
        help="Minimum acceptable normalized correlation for refined matches. Default: 0.08",
    )
    parser.add_argument(
        "--disable-gpu",
        action="store_true",
        help="Force CPU matching even if CUDA-enabled PyTorch is available.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary reference files for debugging.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        default="ffmpeg",
        help="ffmpeg executable name or path. Default: ffmpeg",
    )
    parser.add_argument(
        "--ffprobe-bin",
        default="ffprobe",
        help="ffprobe executable name or path. Default: ffprobe",
    )
    return parser


def ensure_file_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise RecFitError(f"{label} does not exist: {path}")
    if not path.is_file():
        raise RecFitError(f"{label} is not a file: {path}")


def probe_audio_stream(path: Path, ffprobe_bin: str, require_audio: bool) -> AudioStreamInfo:
    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RecFitError(f"ffprobe not found: {ffprobe_bin}") from exc
    except subprocess.CalledProcessError as exc:
        raise FFmpegError(exc.stderr.strip() or f"ffprobe failed for {path}") from exc

    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    audio_stream = next((item for item in streams if item.get("codec_type") == "audio"), None)
    if require_audio and audio_stream is None:
        raise RecFitError(f"No audio stream found in: {path}")

    if audio_stream is None:
        format_duration = float(payload.get("format", {}).get("duration") or 0.0)
        return AudioStreamInfo(
            path=path,
            duration=format_duration,
            sample_rate=0,
            channels=0,
            sample_fmt=None,
            codec_name=None,
            channel_layout=None,
        )

    format_duration = payload.get("format", {}).get("duration")
    duration = float(audio_stream.get("duration") or format_duration or 0.0)
    sample_rate = int(audio_stream.get("sample_rate") or 0)
    channels = int(audio_stream.get("channels") or 0)

    return AudioStreamInfo(
        path=path,
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        sample_fmt=audio_stream.get("sample_fmt"),
        codec_name=audio_stream.get("codec_name"),
        channel_layout=audio_stream.get("channel_layout"),
    )


def create_ffmpeg_progress_bar(description: str, total_seconds: float | None) -> tqdm[Any]:
    if total_seconds is None or total_seconds <= 0:
        return tqdm(total=1.0, desc=description, unit="step")
    return tqdm(total=total_seconds, desc=description, unit="s")


def run_ffmpeg(
    ffmpeg_bin: str,
    args: list[str],
    description: str,
    total_seconds: float | None = None,
) -> None:
    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-v",
        "error",
        *args,
        "-progress",
        "pipe:1",
        "-nostats",
    ]

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RecFitError(f"ffmpeg not found: {ffmpeg_bin}") from exc

    progress_bar = create_ffmpeg_progress_bar(description, total_seconds)
    try:
        if process.stdout is not None:
            for line in process.stdout:
                key, _, value = line.strip().partition("=")
                if key in {"out_time_ms", "out_time_us"} and total_seconds and total_seconds > 0:
                    current_seconds = int(value) / 1_000_000.0
                    progress_bar.n = min(total_seconds, current_seconds)
                    progress_bar.refresh()
                elif key == "progress" and value == "end":
                    if total_seconds and total_seconds > 0:
                        progress_bar.n = total_seconds
                    else:
                        progress_bar.n = progress_bar.total
                    progress_bar.refresh()

        stderr_text = ""
        if process.stderr is not None:
            stderr_text = process.stderr.read()
        return_code = process.wait()
    finally:
        progress_bar.close()

    if return_code != 0:
        raise FFmpegError(stderr_text.strip() or f"ffmpeg failed during: {description}")


def extract_reference_audio(
    ffmpeg_bin: str,
    source: Path,
    target: Path,
    sample_rate: int,
    description: str,
    total_seconds: float,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> None:
    args = ["-i", str(source), "-map", "0:a:0"]
    if start_seconds is not None:
        args.extend(["-ss", f"{start_seconds:.9f}"])
    if duration_seconds is not None:
        args.extend(["-t", f"{duration_seconds:.9f}"])
    args.extend(["-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_f32le", str(target)])
    run_ffmpeg(ffmpeg_bin, args, description=description, total_seconds=total_seconds)


def read_audio_file(path: Path) -> tuple[np.ndarray, int]:
    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    except RuntimeError as exc:
        raise RecFitError(f"Failed to read audio file {path}: {exc}") from exc

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.size == 0:
        raise RecFitError(f"Audio file is empty: {path}")
    return samples, int(sample_rate)


def compute_feature_bundle(samples: np.ndarray, sample_rate: int, band_count: int = 48) -> FeatureBundle:
    nperseg = min(1024, samples.size)
    if nperseg < 64:
        raise AlignmentError("Reference audio is too short to compute matching features")

    noverlap = min(nperseg - 1, int(round(nperseg * 0.75)))
    frequencies, _, stft = signal.stft(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    if stft.size == 0:
        raise AlignmentError("Failed to compute STFT features for matching")

    power = np.abs(stft) ** 2
    grouped_power = []
    for group in np.array_split(np.arange(frequencies.shape[0]), band_count):
        if group.size:
            grouped_power.append(power[group].mean(axis=0))

    features = np.vstack(grouped_power).astype(np.float32)
    features = np.log1p(features)
    features -= features.mean(axis=1, keepdims=True)
    feature_std = np.maximum(features.std(axis=1, keepdims=True), 1e-6)
    features /= feature_std
    energy = np.log1p(power.mean(axis=0)).astype(np.float32)
    hop_seconds = (nperseg - noverlap) / sample_rate
    return FeatureBundle(values=features, hop_seconds=hop_seconds, energy=energy)


def select_anchor_window(
    bundle: FeatureBundle,
    anchor_duration_seconds: float,
    side: str,
) -> tuple[int, int]:
    return select_anchor_windows(bundle, anchor_duration_seconds, side, count=1)[0]


def select_anchor_windows(
    bundle: FeatureBundle,
    anchor_duration_seconds: float,
    side: str,
    count: int,
) -> list[tuple[int, int]]:
    total_frames = bundle.values.shape[1]
    max_anchor_seconds = max(2.0, (total_frames * bundle.hop_seconds) * 0.45)
    effective_anchor_duration_seconds = min(anchor_duration_seconds, max_anchor_seconds)
    anchor_frames = max(8, int(round(effective_anchor_duration_seconds / bundle.hop_seconds)))
    anchor_frames = min(anchor_frames, total_frames)
    if anchor_frames >= total_frames:
        return [(0, total_frames)]

    baseline = float(np.quantile(bundle.energy, 0.2))
    weighted_energy = np.maximum(bundle.energy - baseline, 0.0)
    window_scores = np.convolve(weighted_energy, np.ones(anchor_frames, dtype=np.float32), mode="valid")

    if side == "start":
        search_start = 0
        search_end = max(1, int(round(window_scores.size * 0.7)))
    elif side == "end":
        search_start = max(0, int(round(window_scores.size * 0.5)) - 1)
        search_end = window_scores.size
    else:
        raise ValueError(f"Unsupported side: {side}")

    ranked_indices = np.argsort(window_scores[search_start:search_end])[::-1] + search_start
    minimum_spacing = max(1, anchor_frames // 2)
    selected_indices: list[int] = []
    for candidate_index in ranked_indices:
        if any(abs(int(candidate_index) - existing_index) < minimum_spacing for existing_index in selected_indices):
            continue
        selected_indices.append(int(candidate_index))
        if len(selected_indices) >= count:
            break

    if not selected_indices:
        selected_indices.append(search_start + int(np.argmax(window_scores[search_start:search_end])))
    return [(candidate_index, anchor_frames) for candidate_index in selected_indices]


def normalized_correlation_cpu(haystack: np.ndarray, needle: np.ndarray, description: str) -> np.ndarray:
    if haystack.shape[1] < needle.shape[1]:
        raise AlignmentError("Search space is shorter than the anchor window")

    response = np.zeros(haystack.shape[1] - needle.shape[1] + 1, dtype=np.float64)
    with tqdm(total=haystack.shape[0], desc=description, unit="band", leave=False) as progress_bar:
        for band_index in range(haystack.shape[0]):
            response += signal.fftconvolve(
                haystack[band_index],
                needle[band_index, ::-1],
                mode="valid",
            )
            progress_bar.update(1)

    haystack_power = np.sum(haystack * haystack, axis=0, dtype=np.float64)
    cumulative_power = np.concatenate(([0.0], np.cumsum(haystack_power, dtype=np.float64)))
    window_power = cumulative_power[needle.shape[1] :] - cumulative_power[: -needle.shape[1]]
    needle_norm = float(np.linalg.norm(needle.ravel()))
    denominator = np.sqrt(np.maximum(window_power, 1e-12)) * max(needle_norm, 1e-12)
    return (response / denominator).astype(np.float32)


def normalized_correlation_gpu(haystack: np.ndarray, needle: np.ndarray, device: str) -> np.ndarray:
    if torch is None or torch_functional is None:
        raise AlignmentError("GPU matching requested, but PyTorch is not available")

    haystack_tensor = torch.from_numpy(haystack).to(device=device, dtype=torch.float32).unsqueeze(0)
    needle_tensor = torch.from_numpy(needle[:, ::-1].copy()).to(device=device, dtype=torch.float32).unsqueeze(0)
    ones_kernel = torch.ones_like(needle_tensor)

    dot = torch_functional.conv1d(haystack_tensor, needle_tensor).squeeze(0).squeeze(0)
    power = torch_functional.conv1d(haystack_tensor * haystack_tensor, ones_kernel).squeeze(0).squeeze(0)
    needle_norm = float(np.linalg.norm(needle.ravel()))
    denominator = torch.sqrt(torch.clamp(power, min=1e-12)) * max(needle_norm, 1e-12)
    scores = (dot / denominator).detach().cpu().numpy().astype(np.float32)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return scores


def compute_match_scores(
    haystack: np.ndarray,
    needle: np.ndarray,
    description: str,
    use_gpu: bool,
) -> np.ndarray:
    if use_gpu:
        device = "cuda"
        return normalized_correlation_gpu(haystack, needle, device=device)
    return normalized_correlation_cpu(haystack, needle, description)


def select_top_matches(
    scores: np.ndarray,
    hop_seconds: float,
    count: int,
    min_spacing_frames: int,
) -> list[MatchResult]:
    ranked_indices = np.argsort(scores)[::-1]
    matches: list[MatchResult] = []
    selected_indices: list[int] = []
    minimum_spacing = max(1, min_spacing_frames)

    for candidate_index in ranked_indices:
        if any(abs(int(candidate_index) - existing_index) < minimum_spacing for existing_index in selected_indices):
            continue
        selected_indices.append(int(candidate_index))
        matches.append(
            MatchResult(
                start_seconds=float(candidate_index) * hop_seconds,
                score=float(scores[int(candidate_index)]),
            )
        )
        if len(matches) >= count:
            break

    if not matches:
        raise AlignmentError("No alignment candidates were produced")
    return matches


def format_candidate_list(candidates: list[MatchResult], anchor_start_seconds: float, limit: int = 3) -> str:
    fragments = []
    for candidate in candidates[:limit]:
        fragments.append(
            f"score={candidate.score:.4f}@{format_seconds(candidate.start_seconds - anchor_start_seconds)}"
        )
    return ", ".join(fragments)


def normalize_waveform(samples: np.ndarray) -> np.ndarray:
    centered = samples.astype(np.float32, copy=False) - np.mean(samples, dtype=np.float64)
    peak = float(np.max(np.abs(centered)))
    if peak < 1e-8:
        return centered
    return centered / peak


def normalized_waveform_match(haystack: np.ndarray, needle: np.ndarray) -> MatchResult:
    if haystack.size < needle.size:
        raise AlignmentError("Precision search window is shorter than the anchor waveform")

    haystack = normalize_waveform(haystack)
    needle = normalize_waveform(needle)
    response = signal.fftconvolve(haystack, needle[::-1], mode="valid").astype(np.float64)
    haystack_power = np.square(haystack, dtype=np.float64)
    cumulative_power = np.concatenate(([0.0], np.cumsum(haystack_power, dtype=np.float64)))
    window_power = cumulative_power[needle.size :] - cumulative_power[: -needle.size]
    needle_norm = float(np.linalg.norm(needle))
    denominator = np.sqrt(np.maximum(window_power, 1e-12)) * max(needle_norm, 1e-12)
    scores = response / denominator
    best_index = int(np.argmax(scores))
    return MatchResult(start_seconds=float(best_index), score=float(scores[best_index]))


def refine_alignment(
    ffmpeg_bin: str,
    video_path: Path,
    recording_path: Path,
    anchor_start_seconds: float,
    anchor_duration_seconds: float,
    coarse_video_start_in_recording: float,
    sample_rate: int,
    search_margin_seconds: float,
    temp_dir: Path,
    description_prefix: str,
) -> MatchResult:
    video_window_path = temp_dir / f"{description_prefix}_video_refine.wav"
    recording_window_path = temp_dir / f"{description_prefix}_recording_refine.wav"

    expected_recording_anchor_start = coarse_video_start_in_recording + anchor_start_seconds
    search_start = max(0.0, expected_recording_anchor_start - search_margin_seconds)
    search_end = expected_recording_anchor_start + anchor_duration_seconds + search_margin_seconds
    search_duration = max(anchor_duration_seconds, search_end - search_start)

    extract_reference_audio(
        ffmpeg_bin,
        source=video_path,
        target=video_window_path,
        sample_rate=sample_rate,
        description=f"{description_prefix}: 提取视频精修窗口",
        total_seconds=anchor_duration_seconds,
        start_seconds=anchor_start_seconds,
        duration_seconds=anchor_duration_seconds,
    )
    extract_reference_audio(
        ffmpeg_bin,
        source=recording_path,
        target=recording_window_path,
        sample_rate=sample_rate,
        description=f"{description_prefix}: 提取录音精修窗口",
        total_seconds=search_duration,
        start_seconds=search_start,
        duration_seconds=search_duration,
    )

    video_samples, video_rate = read_audio_file(video_window_path)
    recording_samples, recording_rate = read_audio_file(recording_window_path)
    if video_rate != recording_rate:
        raise AlignmentError("Precision refinement windows use mismatched sample rates")

    match = normalized_waveform_match(recording_samples, video_samples)
    refined_recording_anchor_start = search_start + match.start_seconds / recording_rate
    refined_video_start_in_recording = refined_recording_anchor_start - anchor_start_seconds
    return MatchResult(start_seconds=refined_video_start_in_recording, score=match.score)


def maybe_get_gpu_name(disable_gpu: bool) -> str | None:
    if disable_gpu or torch is None:
        return None
    if not torch.cuda.is_available():
        return None
    return str(torch.cuda.get_device_name(0))


def select_output_codec(sample_fmt: str | None) -> str:
    if sample_fmt is None:
        return "pcm_f32le"
    return PCM_CODEC_BY_SAMPLE_FMT.get(sample_fmt, "pcm_f32le")


def estimate_output_path(
    requested_output: Path | None,
    recording: Path,
    recording_info: AudioStreamInfo,
    video_duration: float,
) -> Path:
    if requested_output is not None:
        return requested_output

    codec = select_output_codec(recording_info.sample_fmt)
    bytes_per_sample = BYTES_BY_CODEC.get(codec, 4)
    estimated_size = video_duration * max(recording_info.sample_rate, 48_000) * max(recording_info.channels, 1) * bytes_per_sample
    suffix = ".w64" if estimated_size > 3.8 * 1024 * 1024 * 1024 else ".wav"
    return recording.with_name(f"{recording.stem}_aligned{suffix}")


def build_atempo_filters(factor: float) -> list[str]:
    if math.isclose(factor, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        return []
    if factor <= 0:
        raise AlignmentError("Tempo factor must be positive")

    remaining = factor
    filters: list[str] = []
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.10f}")
    return filters


def render_aligned_output(
    ffmpeg_bin: str,
    recording: Path,
    output: Path,
    recording_info: AudioStreamInfo,
    video_duration: float,
    video_start_in_recording: float,
    stretch_ratio: float,
) -> None:
    if stretch_ratio <= 0:
        raise AlignmentError("Invalid drift ratio computed for output rendering")

    recording_end = video_start_in_recording + stretch_ratio * video_duration
    trim_start = max(0.0, video_start_in_recording)
    source_span = max(0.0, recording_end - trim_start)
    pad_start_seconds = max(0.0, -video_start_in_recording / stretch_ratio)
    pad_start_samples = int(round(pad_start_seconds * max(recording_info.sample_rate, 1)))

    if pad_start_seconds >= video_duration:
        raise AlignmentError("Recording starts after the video ends; nothing to align")
    if source_span <= 0:
        raise AlignmentError("Computed source span is empty")

    filter_chain = [
        f"atrim=start={trim_start:.9f}:duration={source_span:.9f}",
        "asetpts=PTS-STARTPTS",
        *build_atempo_filters(stretch_ratio),
    ]
    if pad_start_samples > 0:
        filter_chain.append(f"adelay={pad_start_samples}S:all=1")
    filter_chain.append(f"apad=whole_dur={video_duration:.9f}")
    filter_chain.append(f"atrim=duration={video_duration:.9f}")

    codec = select_output_codec(recording_info.sample_fmt)
    output.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "-i",
        str(recording),
        "-map",
        "0:a:0",
        "-af",
        ",".join(filter_chain),
        "-c:a",
        codec,
    ]
    if output.suffix.lower() == ".w64":
        args.extend(["-f", "w64"])
    args.append(str(output))

    run_ffmpeg(
        ffmpeg_bin,
        args,
        description="输出对齐后的录音",
        total_seconds=video_duration,
    )


def format_seconds(value: float) -> str:
    sign = "-" if value < 0 else ""
    absolute_value = abs(value)
    hours = int(absolute_value // 3600)
    minutes = int((absolute_value % 3600) // 60)
    seconds = absolute_value % 60
    return f"{sign}{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def validate_alignment_score(score: float, minimum: float, label: str) -> None:
    if score < minimum:
        raise AlignmentError(
            f"{label} correlation is too low ({score:.4f} < {minimum:.4f}); audio may not match or is too noisy"
        )


def align_recording(arguments: argparse.Namespace) -> Path:
    ensure_file_exists(arguments.video, "Video file")
    ensure_file_exists(arguments.recording, "Recording file")

    if shutil.which(arguments.ffmpeg_bin) is None:
        raise RecFitError(f"ffmpeg executable not found: {arguments.ffmpeg_bin}")
    if shutil.which(arguments.ffprobe_bin) is None:
        raise RecFitError(f"ffprobe executable not found: {arguments.ffprobe_bin}")

    overall_progress = tqdm(total=7, desc="整体进度", unit="step")
    temp_directory: tempfile.TemporaryDirectory[str] | None = None
    try:
        gpu_name = maybe_get_gpu_name(arguments.disable_gpu)
        matcher_label = f"GPU: {gpu_name}" if gpu_name else "CPU"
        tqdm.write(f"匹配后端: {matcher_label}")

        video_info = probe_audio_stream(arguments.video, arguments.ffprobe_bin, require_audio=True)
        recording_info = probe_audio_stream(arguments.recording, arguments.ffprobe_bin, require_audio=True)
        if video_info.duration <= 0:
            raise RecFitError("Could not determine the duration of the video")
        if recording_info.duration <= 0:
            raise RecFitError("Could not determine the duration of the recording")
        overall_progress.update(1)

        output_path = estimate_output_path(arguments.output, arguments.recording, recording_info, video_info.duration)

        temp_directory = tempfile.TemporaryDirectory(prefix="recfit_")
        temp_dir = Path(temp_directory.name)
        video_reference = temp_dir / "video_reference.wav"
        recording_reference = temp_dir / "recording_reference.wav"

        extract_reference_audio(
            arguments.ffmpeg_bin,
            source=arguments.video,
            target=video_reference,
            sample_rate=arguments.reference_rate,
            description="提取视频参考音频",
            total_seconds=video_info.duration,
        )
        extract_reference_audio(
            arguments.ffmpeg_bin,
            source=arguments.recording,
            target=recording_reference,
            sample_rate=arguments.reference_rate,
            description="提取录音参考音频",
            total_seconds=recording_info.duration,
        )
        overall_progress.update(1)

        video_samples, video_reference_rate = read_audio_file(video_reference)
        recording_samples, recording_reference_rate = read_audio_file(recording_reference)
        if video_reference_rate != recording_reference_rate:
            raise AlignmentError("Reference audio sample rates do not match")

        video_features = compute_feature_bundle(video_samples, video_reference_rate)
        recording_features = compute_feature_bundle(recording_samples, recording_reference_rate)
        del video_samples
        del recording_samples
        overall_progress.update(1)

        refined_start_candidates: list[MatchResult] = []
        start_anchor_windows = select_anchor_windows(
            video_features,
            anchor_duration_seconds=arguments.anchor_duration,
            side="start",
            count=4,
        )
        for anchor_index, (start_anchor_frame, anchor_frames) in enumerate(start_anchor_windows, start=1):
            start_anchor_seconds = start_anchor_frame * video_features.hop_seconds
            start_anchor = video_features.values[:, start_anchor_frame : start_anchor_frame + anchor_frames]
            start_anchor_duration_seconds = anchor_frames * video_features.hop_seconds
            start_scores = compute_match_scores(
                recording_features.values,
                start_anchor,
                description=f"起始粗匹配[{anchor_index}]",
                use_gpu=gpu_name is not None,
            )
            start_candidates = select_top_matches(
                start_scores,
                hop_seconds=recording_features.hop_seconds,
                count=3,
                min_spacing_frames=max(1, anchor_frames // 2),
            )
            tqdm.write(
                f"起始粗匹配候选[{anchor_index}] "
                f"anchor={format_seconds(start_anchor_seconds)}: "
                f"{format_candidate_list(start_candidates, start_anchor_seconds)}"
            )

            for candidate_index, coarse_candidate in enumerate(start_candidates, start=1):
                coarse_video_start_in_recording = coarse_candidate.start_seconds - start_anchor_seconds
                refined_candidate = refine_alignment(
                    arguments.ffmpeg_bin,
                    video_path=arguments.video,
                    recording_path=arguments.recording,
                    anchor_start_seconds=start_anchor_seconds,
                    anchor_duration_seconds=start_anchor_duration_seconds,
                    coarse_video_start_in_recording=coarse_video_start_in_recording,
                    sample_rate=arguments.refine_rate,
                    search_margin_seconds=arguments.refine_margin,
                    temp_dir=temp_dir,
                    description_prefix=f"start_{anchor_index}_{candidate_index}",
                )
                tqdm.write(
                    "起始精修候选 "
                    f"{anchor_index}.{candidate_index}: score={refined_candidate.score:.4f}, "
                    f"video@recording={format_seconds(refined_candidate.start_seconds)}"
                )
                refined_start_candidates.append(refined_candidate)

        overall_progress.update(1)

        drift_enabled = video_info.duration >= arguments.drift_threshold_minutes * 60.0
        refined_start: MatchResult | None = None
        stretch_ratio = 1.0
        drift_seconds = 0.0
        if drift_enabled:
            end_anchor_frame, end_anchor_frames = select_anchor_window(
                video_features,
                anchor_duration_seconds=min(arguments.anchor_duration, arguments.drift_anchor_duration),
                side="end",
            )
            end_anchor_seconds = end_anchor_frame * video_features.hop_seconds
            end_anchor = video_features.values[:, end_anchor_frame : end_anchor_frame + end_anchor_frames]

            if end_anchor_seconds <= 0:
                raise AlignmentError("Tail anchor start must be positive for drift estimation")

            end_anchor_duration_seconds = end_anchor_frames * video_features.hop_seconds
            best_scenario: DriftScenario | None = None
            for start_candidate_index, start_candidate in enumerate(refined_start_candidates, start=1):
                expected_end_match = start_candidate.start_seconds + end_anchor_seconds
                slice_start_seconds = max(0.0, expected_end_match - arguments.drift_search_window)
                slice_end_seconds = min(
                    recording_info.duration,
                    expected_end_match + end_anchor_duration_seconds + arguments.drift_search_window,
                )
                if slice_end_seconds - slice_start_seconds < end_anchor_duration_seconds:
                    slice_start_seconds = max(0.0, slice_end_seconds - end_anchor_duration_seconds)

                slice_start_frame = max(0, int(math.floor(slice_start_seconds / recording_features.hop_seconds)))
                slice_end_frame = min(
                    recording_features.values.shape[1],
                    int(math.ceil(slice_end_seconds / recording_features.hop_seconds)),
                )
                search_slice = recording_features.values[:, slice_start_frame:slice_end_frame]
                if search_slice.shape[1] < end_anchor.shape[1]:
                    continue

                end_scores = compute_match_scores(
                    search_slice,
                    end_anchor,
                    description=f"末尾粗匹配[{start_candidate_index}]",
                    use_gpu=gpu_name is not None,
                )
                end_candidates = select_top_matches(
                    end_scores,
                    hop_seconds=recording_features.hop_seconds,
                    count=3,
                    min_spacing_frames=max(1, end_anchor_frames // 3),
                )
                adjusted_end_candidates = [
                    MatchResult(
                        start_seconds=slice_start_frame * recording_features.hop_seconds + candidate.start_seconds,
                        score=candidate.score,
                    )
                    for candidate in end_candidates
                ]
                tqdm.write(
                    f"末尾粗匹配候选[{start_candidate_index}]: "
                    f"{format_candidate_list(adjusted_end_candidates, end_anchor_seconds)}"
                )

                refined_end_candidates: list[MatchResult] = []
                for candidate_index, coarse_candidate in enumerate(adjusted_end_candidates, start=1):
                    coarse_end_video_start = coarse_candidate.start_seconds - end_anchor_seconds
                    refined_candidate = refine_alignment(
                        arguments.ffmpeg_bin,
                        video_path=arguments.video,
                        recording_path=arguments.recording,
                        anchor_start_seconds=end_anchor_seconds,
                        anchor_duration_seconds=end_anchor_duration_seconds,
                        coarse_video_start_in_recording=coarse_end_video_start,
                        sample_rate=arguments.refine_rate,
                        search_margin_seconds=arguments.refine_margin,
                        temp_dir=temp_dir,
                        description_prefix=f"end_{start_candidate_index}_{candidate_index}",
                    )
                    tqdm.write(
                        f"末尾精修候选[{start_candidate_index}.{candidate_index}]: "
                        f"score={refined_candidate.score:.4f}, "
                        f"video@recording={format_seconds(refined_candidate.start_seconds)}"
                    )
                    refined_end_candidates.append(refined_candidate)

                refined_end = max(refined_end_candidates, key=lambda item: item.score)
                candidate_stretch_ratio = 1.0 + (
                    refined_end.start_seconds - start_candidate.start_seconds
                ) / end_anchor_seconds
                if candidate_stretch_ratio <= 0:
                    continue
                candidate_drift_seconds = (candidate_stretch_ratio - 1.0) * video_info.duration
                combined_score = (
                    start_candidate.score
                    + refined_end.score
                    - 6.0 * abs(math.log(candidate_stretch_ratio))
                )
                tqdm.write(
                    f"候选组合[{start_candidate_index}]: "
                    f"start={format_seconds(start_candidate.start_seconds)}, "
                    f"end={format_seconds(refined_end.start_seconds)}, "
                    f"stretch={candidate_stretch_ratio:.9f}, "
                    f"combined={combined_score:.4f}"
                )

                scenario = DriftScenario(
                    start_match=start_candidate,
                    end_match=refined_end,
                    stretch_ratio=candidate_stretch_ratio,
                    drift_seconds=candidate_drift_seconds,
                    combined_score=combined_score,
                )
                if best_scenario is None or scenario.combined_score > best_scenario.combined_score:
                    best_scenario = scenario

            if best_scenario is None:
                raise AlignmentError("Failed to produce a valid start/end alignment scenario")

            refined_start = best_scenario.start_match
            refined_end = best_scenario.end_match
            validate_alignment_score(refined_start.score, arguments.min_correlation, "Start alignment")
            validate_alignment_score(refined_end.score, arguments.min_correlation, "End alignment")

            stretch_ratio = best_scenario.stretch_ratio
            drift_seconds = best_scenario.drift_seconds
            if stretch_ratio <= 0.5 or stretch_ratio >= 1.5:
                raise AlignmentError(
                    f"Estimated drift ratio is implausible ({stretch_ratio:.6f}); input audio may not match"
                )
        else:
            refined_start = max(refined_start_candidates, key=lambda item: item.score)
            validate_alignment_score(refined_start.score, arguments.min_correlation, "Start alignment")
        overall_progress.update(1)

        render_aligned_output(
            arguments.ffmpeg_bin,
            recording=arguments.recording,
            output=output_path,
            recording_info=recording_info,
            video_duration=video_info.duration,
            video_start_in_recording=refined_start.start_seconds,
            stretch_ratio=stretch_ratio,
        )
        overall_progress.update(1)

        tqdm.write(f"视频时长: {format_seconds(video_info.duration)}")
        tqdm.write(f"起始偏移(video@recording): {format_seconds(refined_start.start_seconds)}")
        if drift_enabled:
            tqdm.write(f"线性漂移: {drift_seconds * 1000.0:.3f} ms")
            tqdm.write(f"拉伸系数: {stretch_ratio:.9f}")
        else:
            tqdm.write("线性漂移: 未启用，视频时长低于阈值")
        tqdm.write(f"输出文件: {output_path}")
        overall_progress.update(1)

        return output_path
    finally:
        overall_progress.close()
        if temp_directory is not None:
            if arguments.keep_temp:
                tqdm.write(f"临时文件保留在: {temp_directory.name}")
            else:
                temp_directory.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    try:
        align_recording(arguments)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except RecFitError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive path
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())