# transcribe.py

from __future__ import annotations

import argparse
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

from faster_whisper import WhisperModel

# -------------------------
# Optional: Rich (pretty + clean progress)
# -------------------------
USE_RICH = False
try:
    from rich.console import Console
    from rich.progress import (
        Progress,
        SpinnerColumn,
        BarColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
        TaskProgressColumn,
    )
    from rich.text import Text

    USE_RICH = True
except Exception:
    USE_RICH = False

from tqdm import tqdm


# -------------------------
# Small helpers
# -------------------------
def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def short_name(name: str, limit: int = 72) -> str:
    if len(name) <= limit:
        return name
    return name[: limit - 3] + "..."


def normalize_text(text: str) -> str:
    t = re.sub(r"[ \t]+", " ", text)
    return t.strip()


def format_srt_time(seconds: float) -> str:
    td = timedelta(seconds=max(0.0, seconds))
    total_ms = int(td.total_seconds() * 1000)

    hh = total_ms // 3_600_000
    mm = (total_ms % 3_600_000) // 60_000
    ss = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def format_vtt_time(seconds: float) -> str:
    td = timedelta(seconds=max(0.0, seconds))
    total_ms = int(td.total_seconds() * 1000)

    hh = total_ms // 3_600_000
    mm = (total_ms % 3_600_000) // 60_000
    ss = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}"


def file_size_kb(p: Path) -> float:
    try:
        return p.stat().st_size / 1024.0
    except Exception:
        return 0.0


# -------------------------
# Data model
# -------------------------
@dataclass(frozen=True)
class SegmentRow:
    idx: int
    start: float
    end: float
    text: str


# -------------------------
# Writers
# -------------------------
def write_txt(rows: List[SegmentRow], path: Path) -> None:
    content = "\n".join(r.text for r in rows).strip() + "\n"
    path.write_text(content, encoding="utf-8")


def write_srt(rows: List[SegmentRow], path: Path) -> None:
    lines: List[str] = []
    for r in rows:
        lines.append(str(r.idx))
        lines.append(f"{format_srt_time(r.start)} --> {format_srt_time(r.end)}")
        lines.append(r.text)
        lines.append("")
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_vtt(rows: List[SegmentRow], path: Path) -> None:
    lines: List[str] = ["WEBVTT", ""]
    for r in rows:
        lines.append(f"{format_vtt_time(r.start)} --> {format_vtt_time(r.end)}")
        lines.append(r.text)
        lines.append("")
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


# -------------------------
# Media utils
# -------------------------
def get_media_duration_seconds(path: Path, verbose: bool, log: "Logger") -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    t0 = time.perf_counter()
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        sec = float(out.strip())
        if verbose:
            log.debug(f"ffprobe duration={sec:.2f}s ({time.perf_counter() - t0:.2f}s) for {path.name}")
        return sec
    except Exception as e:
        if verbose:
            log.debug(f"ffprobe failed ({time.perf_counter() - t0:.2f}s) for {path.name}: {e}")
        return 0.0


def outputs_exist(out_dir: Path, stem: str, skip_mode: str) -> bool:
    exts = (".txt", ".srt", ".vtt")
    paths = [(out_dir / f"{stem}{ext}") for ext in exts]
    return all(p.exists() for p in paths) if skip_mode == "all" else any(p.exists() for p in paths)


def iter_media_files(video_dir: Path) -> List[Path]:
    exts = ("*.mp4", "*.m4a", "*.mp3", "*.wav")
    files: List[Path] = []
    for pat in exts:
        files.extend(video_dir.glob(pat))
    return sorted(files)


# -------------------------
# Logger (clean: never breaks progress)
# -------------------------
class Logger:
    """
    乾淨規則：
    - Rich 模式：若有 progress，log 用 progress.console.print()；否則用 Console.print()
    - 非 Rich：用 tqdm.write()
    """

    def __init__(self, verbose: bool) -> None:
        self.verbose = verbose
        self.console: Optional["Console"] = Console() if USE_RICH else None
        self.progress: Optional["Progress"] = None

    def attach_progress(self, progress: Optional["Progress"]) -> None:
        self.progress = progress

    def info(self, msg: str) -> None:
        self._log("INFO", msg)

    def warn(self, msg: str) -> None:
        self._log("WARN", msg)

    def error(self, msg: str) -> None:
        self._log("ERROR", msg)

    def debug(self, msg: str) -> None:
        if self.verbose:
            self._log("DEBUG", msg)

    def _log(self, level: str, msg: str) -> None:
        if USE_RICH and self.console:
            style = {"INFO": "cyan", "WARN": "yellow", "ERROR": "red", "DEBUG": "dim"}.get(level, "white")
            line = Text(f"[{ts()}] {level:<5} ", style="dim")
            line.append(msg, style=style)

            if self.progress is not None:
                self.progress.console.print(line)
            else:
                self.console.print(line)
        else:
            tqdm.write(f"[{ts()}] {level:<5} {msg}")


# -------------------------
# Progress builders
# -------------------------
def make_rich_progress() -> "Progress":
    return Progress(
        SpinnerColumn(style="bold magenta"),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]{task.fields[detail]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        transient=True,  # 收掉進度條，不留殘影
        expand=True,
    )


# -------------------------
# Core: transcribe one (no noisy logs during progress)
# -------------------------
def transcribe_one(
    in_path: Path,
    out_dir: Path,
    model: WhisperModel,
    language: str,
    beam_size: int,
    verbose: bool,
    log: Logger,
    rich_progress: Optional["Progress"] = None,
    rich_task_id: Optional[int] = None,
) -> Tuple[int, float, Path, Path, Path]:
    # duration（verbose 才印）
    total_sec = get_media_duration_seconds(in_path, verbose=verbose, log=log)
    if verbose:
        if total_sec > 0:
            log.info(f"duration: {total_sec/60:.1f} min ({total_sec:.1f}s)")
        else:
            log.warn("duration: unknown (no ffprobe or failed)")

    # transcribe
    t0 = time.perf_counter()
    segments, info = model.transcribe(
        str(in_path),
        language=language,
        beam_size=beam_size,
        vad_filter=True,
    )

    rows: List[SegmentRow] = []
    idx = 1
    last_end = 0.0

    # ---- Rich mode ----
    if USE_RICH and rich_progress and rich_task_id is not None:
        rich_progress.update(
            rich_task_id,
            total=total_sec if total_sec > 0 else None,
            completed=0,
            detail=f"{short_name(in_path.name)} | seg=0",
        )

        for seg in segments:
            text = normalize_text(seg.text)
            if not text:
                continue

            end = float(seg.end)
            start = float(seg.start)
            rows.append(SegmentRow(idx=idx, start=start, end=end, text=text))
            idx += 1

            if total_sec > 0 and end > last_end:
                rich_progress.advance(rich_task_id, end - last_end)
                last_end = end

            if total_sec > 0:
                pct = (end / total_sec) * 100.0
                detail = f"{pct:5.1f}% | {end:7.1f}/{total_sec:.1f}s | seg={len(rows)}"
            else:
                detail = f"at {end:.1f}s | seg={len(rows)}"

            rich_progress.update(rich_task_id, detail=detail)

    # ---- tqdm fallback ----
    else:
        pbar = tqdm(
            total=total_sec if total_sec > 0 else None,
            unit="sec",
            dynamic_ncols=True,
            desc="ASR",
            leave=False,
        )

        for seg in segments:
            text = normalize_text(seg.text)
            if not text:
                continue

            end = float(seg.end)
            start = float(seg.start)
            rows.append(SegmentRow(idx=idx, start=start, end=end, text=text))
            idx += 1

            if total_sec > 0:
                if end > last_end:
                    pbar.update(end - last_end)
                    last_end = end
                pct = (end / total_sec) * 100.0
                pbar.set_postfix_str(f"{short_name(in_path.name, 48)} | {pct:5.1f}% | {end:7.1f}/{total_sec:.1f}s | seg={len(rows)}")
            else:
                pbar.set_postfix_str(f"{short_name(in_path.name, 48)} | at {end:.1f}s | seg={len(rows)}")

        pbar.close()

    cost_sec = time.perf_counter() - t0

    # write
    base = in_path.stem
    txt_path = out_dir / f"{base}.txt"
    srt_path = out_dir / f"{base}.srt"
    vtt_path = out_dir / f"{base}.vtt"

    write_txt(rows, txt_path)
    write_srt(rows, srt_path)
    write_vtt(rows, vtt_path)

    if verbose:
        log.info(f"lang: {info.language} (p={info.language_probability:.2f})")

    return len(rows), cost_sec, txt_path, srt_path, vtt_path


# -------------------------
# Main
# -------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Video/Audio -> TXT/SRT/VTT (faster-whisper) with clean output")
    parser.add_argument("input", nargs="?", type=str, help="single file path, e.g. video.mp4")
    parser.add_argument("--video_dir", type=str, default=None, help="batch mode: scan this folder for media files")
    parser.add_argument("--skip_mode", type=str, default="any", choices=["any", "all"], help="skip if outputs exist")
    parser.add_argument("--outdir", type=str, default="out", help="output directory")
    parser.add_argument("--model", type=str, default="medium", help="tiny|base|small|medium|large-v2|large-v3 ...")
    parser.add_argument("--device", type=str, default="cpu", help="cpu|cuda")
    parser.add_argument("--compute_type", type=str, default="int8", help="int8|int8_float16|float16|float32 ...")
    parser.add_argument("--language", type=str, default="zh", help="language code, e.g. zh, en")
    parser.add_argument("--beam_size", type=int, default=5, help="beam size (cpu 建議 3~5)")
    parser.add_argument("--verbose", action="store_true", help="more logs (duration/ffprobe/lang)")
    args = parser.parse_args()

    log = Logger(verbose=args.verbose)

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"outdir: {out_dir.resolve()}")
    log.info(f"config: model={args.model}, device={args.device}, compute_type={args.compute_type}, lang={args.language}, beam={args.beam_size}")

    # load model
    log.info("model: loading...")
    t0 = time.perf_counter()

    if USE_RICH:
        console = Console()
        with console.status("[bold magenta]Loading model...[/bold magenta]"):
            model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    else:
        spinner = tqdm(total=1, desc="Loading model", dynamic_ncols=True)
        try:
            model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
            spinner.update(1)
        finally:
            spinner.close()

    log.info(f"model: ready ({time.perf_counter() - t0:.2f}s)")

    # batch
    if args.video_dir is not None:
        video_dir = Path(args.video_dir)
        if not video_dir.exists():
            raise SystemExit(f"❌ Folder not found: {video_dir}")

        files = iter_media_files(video_dir)
        log.info(f"scan: {video_dir.resolve()}")
        log.info(f"scan: found {len(files)} files")

        if not files:
            log.warn("no media files found")
            return

        total = len(files)
        done = 0
        skipped = 0
        failed = 0

        if USE_RICH:
            progress = make_rich_progress()
            log.attach_progress(progress)

            with progress:
                batch_task = progress.add_task("Batch", total=total, detail="")

                for i, in_path in enumerate(files, start=1):
                    # batch line
                    progress.update(batch_task, detail=f"{i}/{total} {short_name(in_path.name, 42)}")

                    if outputs_exist(out_dir, in_path.stem, args.skip_mode):
                        log.info(f"SKIP [{i}/{total}] {short_name(in_path.name)}")
                        skipped += 1
                        progress.advance(batch_task, 1)
                        continue

                    log.info(f"RUN  [{i}/{total}] {short_name(in_path.name)}")

                    asr_task = progress.add_task("ASR", total=None, detail="0.0% | seg=0")
                    try:
                        seg_count, cost_sec, txt_path, srt_path, vtt_path = transcribe_one(
                            in_path=in_path,
                            out_dir=out_dir,
                            model=model,
                            language=args.language,
                            beam_size=args.beam_size,
                            verbose=args.verbose,
                            log=log,
                            rich_progress=progress,
                            rich_task_id=asr_task,
                        )
                        done += 1
                        log.info(
                            f"OK   [{i}/{total}] cost={cost_sec/60:.1f}m seg={seg_count} -> "
                            f"{txt_path.name}({file_size_kb(txt_path):.1f}KB), "
                            f"{srt_path.name}({file_size_kb(srt_path):.1f}KB), "
                            f"{vtt_path.name}({file_size_kb(vtt_path):.1f}KB)"
                        )
                    except Exception as e:
                        failed += 1
                        log.error(f"FAIL [{i}/{total}] {short_name(in_path.name)} -> {e}")
                    finally:
                        progress.remove_task(asr_task)
                        progress.advance(batch_task, 1)

            log.attach_progress(None)

        else:
            batch_pbar = tqdm(total=total, desc="Batch", dynamic_ncols=True)
            for i, in_path in enumerate(files, start=1):
                batch_pbar.set_postfix_str(f"{i}/{total} {short_name(in_path.name, 36)}")

                if outputs_exist(out_dir, in_path.stem, args.skip_mode):
                    log.info(f"SKIP [{i}/{total}] {short_name(in_path.name)}")
                    skipped += 1
                    batch_pbar.update(1)
                    continue

                log.info(f"RUN  [{i}/{total}] {short_name(in_path.name)}")
                try:
                    seg_count, cost_sec, txt_path, srt_path, vtt_path = transcribe_one(
                        in_path=in_path,
                        out_dir=out_dir,
                        model=model,
                        language=args.language,
                        beam_size=args.beam_size,
                        verbose=args.verbose,
                        log=log,
                    )
                    done += 1
                    log.info(
                        f"OK   [{i}/{total}] cost={cost_sec/60:.1f}m seg={seg_count} -> "
                        f"{txt_path.name}({file_size_kb(txt_path):.1f}KB), "
                        f"{srt_path.name}({file_size_kb(srt_path):.1f}KB), "
                        f"{vtt_path.name}({file_size_kb(vtt_path):.1f}KB)"
                    )
                except Exception as e:
                    failed += 1
                    log.error(f"FAIL [{i}/{total}] {short_name(in_path.name)} -> {e}")
                finally:
                    batch_pbar.update(1)

            batch_pbar.close()

        log.info("==== Summary ====")
        log.info(f"done={done}, skipped={skipped}, failed={failed}")
        log.info(f"output={out_dir.resolve()}")
        return

    # single file
    if not args.input:
        raise SystemExit("❌ 你要嘛給 input 檔案，要嘛給 --video_dir")

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"❌ File not found: {in_path}")

    if outputs_exist(out_dir, in_path.stem, args.skip_mode):
        log.info(f"SKIP {short_name(in_path.name)} (outputs exist)")
        return

    log.info(f"RUN  {short_name(in_path.name)}")

    if USE_RICH:
        progress = make_rich_progress()
        log.attach_progress(progress)

        with progress:
            asr_task = progress.add_task("ASR", total=None, detail="0.0% | seg=0")
            seg_count, cost_sec, txt_path, srt_path, vtt_path = transcribe_one(
                in_path=in_path,
                out_dir=out_dir,
                model=model,
                language=args.language,
                beam_size=args.beam_size,
                verbose=args.verbose,
                log=log,
                rich_progress=progress,
                rich_task_id=asr_task,
            )

        log.attach_progress(None)
    else:
        seg_count, cost_sec, txt_path, srt_path, vtt_path = transcribe_one(
            in_path=in_path,
            out_dir=out_dir,
            model=model,
            language=args.language,
            beam_size=args.beam_size,
            verbose=args.verbose,
            log=log,
        )

    log.info(
        f"OK   cost={cost_sec/60:.1f}m seg={seg_count} -> "
        f"{txt_path.name}({file_size_kb(txt_path):.1f}KB), "
        f"{srt_path.name}({file_size_kb(srt_path):.1f}KB), "
        f"{vtt_path.name}({file_size_kb(vtt_path):.1f}KB)"
    )


if __name__ == "__main__":
    main()
