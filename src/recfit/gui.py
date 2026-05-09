from __future__ import annotations

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_terminal_control(text: str) -> str:
    sanitized = ANSI_ESCAPE_RE.sub("", text)
    sanitized = sanitized.replace("\r", "\n")
    return sanitized


def default_output_filename(video_path: str | Path | None) -> str:
    if video_path is None:
        return "aligned_recording.wav"

    video_value = str(video_path).strip()
    if not video_value:
        return "aligned_recording.wav"

    path = Path(video_value)
    if path.stem:
        return f"{path.stem}_aligned.wav"
    return "aligned_recording.wav"


def default_output_path(video_path: str | Path | None) -> str:
    if video_path is None:
        return ""

    video_value = str(video_path).strip()
    if not video_value:
        return ""

    path = Path(video_value)
    if not path.stem:
        return ""
    return str(path.with_name(default_output_filename(path)))


def terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return

    if sys.platform.startswith("win"):
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            check=False,
            capture_output=True,
            text=True,
        )
        return

    try:
        process.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        return


class RecFitGuiApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("RecFit GUI")
        self.root.geometry("980x760")
        self.root.minsize(900, 680)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.process: subprocess.Popen[str] | None = None
        self.process_thread: threading.Thread | None = None
        self.output_queue: Queue[tuple[str, Any]] = Queue()
        self.was_cancelled = False
        self.output_is_auto = True
        self.updating_output_programmatically = False

        self.video_var = tk.StringVar()
        self.recording_var = tk.StringVar()
        self.output_var = tk.StringVar()

        self.reference_rate_var = tk.StringVar(value="4000")
        self.refine_rate_var = tk.StringVar(value="16000")
        self.anchor_duration_var = tk.StringVar(value="30")
        self.refine_margin_var = tk.StringVar(value="2")
        self.drift_threshold_var = tk.StringVar(value="20")
        self.drift_anchor_duration_var = tk.StringVar(value="8")
        self.drift_search_window_var = tk.StringVar(value="5")
        self.min_correlation_var = tk.StringVar(value="0.08")
        self.ffmpeg_bin_var = tk.StringVar(value="ffmpeg")
        self.ffprobe_bin_var = tk.StringVar(value="ffprobe")

        self.disable_gpu_var = tk.BooleanVar(value=False)
        self.keep_temp_var = tk.BooleanVar(value=False)

        self.status_var = tk.StringVar(value="就绪")

        self.start_button: ttk.Button | None = None
        self.cancel_button: ttk.Button | None = None
        self.progress_bar: ttk.Progressbar | None = None
        self.log_widget: scrolledtext.ScrolledText | None = None
        self.restore_output_button: ttk.Button | None = None

        self._build_ui()
        self.output_var.trace_add("write", self._on_output_var_changed)
        self._poll_output_queue()

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(4, weight=1)

        files_frame = ttk.LabelFrame(container, text="文件")
        files_frame.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        files_frame.columnconfigure(1, weight=1)
        self._add_path_row(
            files_frame,
            row=0,
            label="视频文件",
            variable=self.video_var,
            browse_command=self._choose_video,
        )
        self._add_path_row(
            files_frame,
            row=1,
            label="录音文件",
            variable=self.recording_var,
            browse_command=self._choose_recording,
        )
        self._add_path_row(
            files_frame,
            row=2,
            label="输出文件",
            variable=self.output_var,
            browse_command=self._choose_output,
            extra_button_text="恢复自动",
            extra_button_command=self._restore_auto_output_path,
            hint="留空则自动生成 <视频名>_aligned.wav 或 .w64",
        )

        params_frame = ttk.LabelFrame(container, text="参数")
        params_frame.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        for column in range(4):
            params_frame.columnconfigure(column, weight=1 if column % 2 == 1 else 0)

        parameter_rows = [
            ("参考采样率", self.reference_rate_var, "精修采样率", self.refine_rate_var),
            ("锚点时长(秒)", self.anchor_duration_var, "精修边距(秒)", self.refine_margin_var),
            ("漂移阈值(分钟)", self.drift_threshold_var, "漂移尾锚(秒)", self.drift_anchor_duration_var),
            ("漂移搜索窗(秒)", self.drift_search_window_var, "最小相关阈值", self.min_correlation_var),
            ("ffmpeg", self.ffmpeg_bin_var, "ffprobe", self.ffprobe_bin_var),
        ]
        for row_index, (left_label, left_var, right_label, right_var) in enumerate(parameter_rows):
            ttk.Label(params_frame, text=left_label).grid(row=row_index, column=0, sticky="w", padx=(8, 6), pady=6)
            ttk.Entry(params_frame, textvariable=left_var).grid(row=row_index, column=1, sticky="ew", padx=(0, 14), pady=6)
            ttk.Label(params_frame, text=right_label).grid(row=row_index, column=2, sticky="w", padx=(8, 6), pady=6)
            ttk.Entry(params_frame, textvariable=right_var).grid(row=row_index, column=3, sticky="ew", padx=(0, 8), pady=6)

        options_frame = ttk.LabelFrame(container, text="运行选项")
        options_frame.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        ttk.Checkbutton(options_frame, text="禁用 GPU", variable=self.disable_gpu_var).grid(
            row=0,
            column=0,
            sticky="w",
            padx=10,
            pady=8,
        )
        ttk.Checkbutton(options_frame, text="保留临时文件", variable=self.keep_temp_var).grid(
            row=0,
            column=1,
            sticky="w",
            padx=10,
            pady=8,
        )

        action_frame = ttk.Frame(container)
        action_frame.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        action_frame.columnconfigure(2, weight=1)

        self.start_button = ttk.Button(action_frame, text="开始处理", command=self.start_processing)
        self.start_button.grid(row=0, column=0, padx=(0, 8))

        self.cancel_button = ttk.Button(action_frame, text="取消", command=self.cancel_processing, state="disabled")
        self.cancel_button.grid(row=0, column=1, padx=(0, 12))

        ttk.Label(action_frame, textvariable=self.status_var).grid(row=0, column=2, sticky="w")

        self.progress_bar = ttk.Progressbar(action_frame, mode="indeterminate")
        self.progress_bar.grid(row=0, column=3, sticky="ew", padx=(12, 0))

        log_frame = ttk.LabelFrame(container, text="日志")
        log_frame.grid(row=4, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self.log_widget = scrolledtext.ScrolledText(log_frame, wrap="word", font=("Consolas", 10))
        self.log_widget.grid(row=0, column=0, sticky="nsew")
        self.log_widget.configure(state="disabled")

        footer = ttk.Label(
            container,
            text="GUI 通过当前 Python 环境调用 recfit CLI。请确保 ffmpeg/ffprobe 可执行文件可用。",
        )
        footer.grid(row=5, column=0, sticky="w", pady=(10, 0))

    def _add_path_row(
        self,
        parent: ttk.LabelFrame,
        row: int,
        label: str,
        variable: tk.StringVar,
        browse_command: Any,
        extra_button_text: str | None = None,
        extra_button_command: Any | None = None,
        hint: str | None = None,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(8, 6), pady=6)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=6)
        ttk.Button(parent, text="浏览...", command=browse_command).grid(row=row, column=2, padx=(0, 8), pady=6)
        if extra_button_text and extra_button_command is not None:
            extra_button = ttk.Button(parent, text=extra_button_text, command=extra_button_command)
            extra_button.grid(row=row, column=3, padx=(0, 8), pady=6)
            if label == "输出文件":
                self.restore_output_button = extra_button
        if hint:
            hint_column = 4 if extra_button_text and extra_button_command is not None else 3
            ttk.Label(parent, text=hint).grid(row=row, column=hint_column, sticky="w", padx=(0, 8), pady=6)

    def _set_output_value(self, value: str, auto_mode: bool) -> None:
        self.updating_output_programmatically = True
        try:
            self.output_is_auto = auto_mode
            self.output_var.set(value)
        finally:
            self.updating_output_programmatically = False

    def _apply_auto_output_path(self) -> None:
        self._set_output_value(default_output_path(self.video_var.get()), auto_mode=True)

    def _restore_auto_output_path(self) -> None:
        self._apply_auto_output_path()

    def _on_output_var_changed(self, *_args: str) -> None:
        if self.updating_output_programmatically:
            return
        self.output_is_auto = not self.output_var.get().strip()

    def _set_video_path(self, selected: str) -> None:
        self.video_var.set(selected)
        if self.output_is_auto:
            self._apply_auto_output_path()

    def _choose_video(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("Video files", "*.mp4 *.mov *.mkv *.avi *.mxf"), ("All files", "*.*")],
        )
        if selected:
            self._set_video_path(selected)

    def _choose_recording(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择录音文件",
            filetypes=[("Audio files", "*.wav *.w64 *.flac *.aif *.aiff *.m4a *.aac"), ("All files", "*.*")],
        )
        if selected:
            self.recording_var.set(selected)

    def _choose_output(self) -> None:
        initial_file = default_output_filename(self.video_var.get())
        initial_dir = None
        video_value = self.video_var.get().strip()
        if video_value:
            initial_dir = str(Path(video_value).parent)

        selected = filedialog.asksaveasfilename(
            title="选择输出文件",
            defaultextension=".wav",
            initialfile=initial_file,
            initialdir=initial_dir,
            filetypes=[("Wave files", "*.wav *.w64"), ("All files", "*.*")],
        )
        if selected:
            self._set_output_value(selected, auto_mode=False)

    def _append_log(self, message: str) -> None:
        if self.log_widget is None:
            return

        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", message)
        if not message.endswith("\n"):
            self.log_widget.insert("end", "\n")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def _set_running_state(self, is_running: bool) -> None:
        if self.start_button is not None:
            self.start_button.configure(state="disabled" if is_running else "normal")
        if self.cancel_button is not None:
            self.cancel_button.configure(state="normal" if is_running else "disabled")
        if self.progress_bar is not None:
            if is_running:
                self.progress_bar.start(12)
            else:
                self.progress_bar.stop()

    def _build_command(self) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "recfit.cli",
            self.video_var.get().strip(),
            self.recording_var.get().strip(),
        ]

        output_value = self.output_var.get().strip()
        if output_value and not self.output_is_auto:
            command.extend(["-o", output_value])

        command.extend(
            [
                "--reference-rate",
                self.reference_rate_var.get().strip(),
                "--refine-rate",
                self.refine_rate_var.get().strip(),
                "--anchor-duration",
                self.anchor_duration_var.get().strip(),
                "--refine-margin",
                self.refine_margin_var.get().strip(),
                "--drift-threshold-minutes",
                self.drift_threshold_var.get().strip(),
                "--drift-search-window",
                self.drift_search_window_var.get().strip(),
                "--drift-anchor-duration",
                self.drift_anchor_duration_var.get().strip(),
                "--min-correlation",
                self.min_correlation_var.get().strip(),
                "--ffmpeg-bin",
                self.ffmpeg_bin_var.get().strip(),
                "--ffprobe-bin",
                self.ffprobe_bin_var.get().strip(),
            ]
        )

        if self.disable_gpu_var.get():
            command.append("--disable-gpu")
        if self.keep_temp_var.get():
            command.append("--keep-temp")
        return command

    def _validate_required_inputs(self) -> bool:
        video_path = self.video_var.get().strip()
        recording_path = self.recording_var.get().strip()
        if not video_path or not Path(video_path).is_file():
            messagebox.showerror("输入错误", "请选择有效的视频文件。")
            return False
        if not recording_path or not Path(recording_path).is_file():
            messagebox.showerror("输入错误", "请选择有效的录音文件。")
            return False
        return True

    def start_processing(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        if not self._validate_required_inputs():
            return

        command = self._build_command()
        self._append_log("=" * 72)
        self._append_log("启动命令:")
        if self.output_is_auto:
            suggested_output = default_output_path(self.video_var.get())
            if suggested_output:
                self._append_log(
                    f"输出路径: 自动命名模式，建议文件名为 {suggested_output}，必要时会自动切换为 .w64"
                )
        self._append_log(" ".join(f'"{part}"' if " " in part else part for part in command))
        self.status_var.set("处理中...")
        self.was_cancelled = False
        self._set_running_state(True)

        creationflags = 0
        if sys.platform.startswith("win"):
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        self.process_thread = threading.Thread(target=self._read_process_output, daemon=True)
        self.process_thread.start()

    def _read_process_output(self) -> None:
        assert self.process is not None
        process = self.process

        if process.stdout is not None:
            for line in process.stdout:
                sanitized = strip_terminal_control(line)
                if sanitized.strip():
                    self.output_queue.put(("log", sanitized.rstrip("\n")))
        return_code = process.wait()
        self.output_queue.put(("done", return_code))

    def _poll_output_queue(self) -> None:
        try:
            while True:
                event_type, payload = self.output_queue.get_nowait()
                if event_type == "log":
                    self._append_log(str(payload))
                elif event_type == "done":
                    self._finish_process(int(payload))
        except Empty:
            pass
        finally:
            try:
                self.root.after(120, self._poll_output_queue)
            except tk.TclError:
                pass

    def _finish_process(self, return_code: int) -> None:
        if self.process is None and self.process_thread is None:
            return

        self._set_running_state(False)
        self.process = None
        self.process_thread = None

        if self.was_cancelled:
            self.was_cancelled = False
            self.status_var.set("已取消")
            self._append_log("处理已取消。")
        elif return_code == 0:
            self.status_var.set("处理完成")
            self._append_log("处理完成。")
            messagebox.showinfo("RecFit", "处理完成。")
        else:
            self.status_var.set("处理失败")
            self._append_log(f"处理失败，退出码: {return_code}")
            messagebox.showerror("RecFit", f"处理失败，退出码: {return_code}")

    def cancel_processing(self) -> None:
        if self.process is None:
            return
        self.status_var.set("正在取消...")
        self.was_cancelled = True
        terminate_process_tree(self.process)

    def on_close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            should_quit = messagebox.askyesno("RecFit", "任务仍在运行，确定要退出并终止处理吗？")
            if not should_quit:
                return
            self.was_cancelled = True
            terminate_process_tree(self.process)
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    RecFitGuiApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())