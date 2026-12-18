#!/usr/bin/env python3
"""Windowed, resumable Hugging Face Clef 27B video evaluation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
BASE_CURATOR_DIR = SCRIPTS_DIR if (SCRIPTS_DIR / "video_curator.py").is_file() else SCRIPT_DIR
if str(BASE_CURATOR_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_CURATOR_DIR))

import video_curator as base


def load_config(config_path: Path, questions_path: Path) -> base.Config:
    cfg = base.Config.load(config_path, questions_path=questions_path)
    _normalize_question_types(cfg)
    _validate_runtime_config(cfg)
    return cfg


def _normalize_question_types(cfg: base.Config) -> None:
    for question in cfg.questions:
        if question.type == "bool":
            question.type = "noul"
        elif question.type not in {"noul", "choice", "score"}:
            raise ValueError(
                f"Unsupported question type {question.type!r} for Clef 27B; "
                "supported types are bool, noul, choice, and score"
            )


def _validate_runtime_config(cfg: base.Config) -> None:
    video = cfg.raw.get("video", {})
    window_sec = float(video.get("window_sec", 30))
    overlap_sec = float(video.get("overlap_sec", 0))
    frames = int(video.get("frames_per_window", 4))
    max_side = int(video.get("max_side", 1024))
    image_format = str(video.get("image_format", "jpeg")).lower()
    if window_sec <= 0:
        raise ValueError("video.window_sec must be greater than zero")
    if overlap_sec < 0 or overlap_sec >= window_sec:
        raise ValueError("video.overlap_sec must be >= 0 and less than window_sec")
    if not 1 <= frames <= 8:
        raise ValueError("video.frames_per_window must be between 1 and 8")
    if max_side < 384 or max_side > 1280:
        raise ValueError("video.max_side must be between 384 and 1280")
    if image_format not in {"jpeg", "png"}:
        raise ValueError("video.image_format must be jpeg or png")
    quality = int(video.get("jpeg_quality", 92))
    if not 1 <= quality <= 100:
        raise ValueError("video.jpeg_quality must be between 1 and 100")
    candidates_per_frame = int(video.get("candidates_per_frame", 3))
    if not 1 <= candidates_per_frame <= 5:
        raise ValueError("video.candidates_per_frame must be between 1 and 5")
    model = cfg.model
    if model.get("kv_cache_type", "f16") not in {"f16", "q8_0"}:
        raise ValueError("model.kv_cache_type may only be f16 or q8_0")
    if int(model.get("num_ctx", 16384)) not in {8192, 16384}:
        raise ValueError("model.num_ctx must be 8192 or 16384")
    if not cfg.questions:
        raise ValueError("The shared questions file must contain at least one question")


def window_ranges(duration: float, window_sec: float, overlap_sec: float) -> list[tuple[float, float]]:
    """Return sequential windows covering the complete duration, including its tail."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration must be a positive finite number")
    if window_sec <= 0 or overlap_sec < 0 or overlap_sec >= window_sec:
        raise ValueError("Invalid window or overlap duration")
    step = window_sec - overlap_sec
    result = []
    start = 0.0
    while start < duration:
        end = min(start + window_sec, duration)
        result.append((start, end))
        if end >= duration:
            break
        start += step
    return result


def _frame_quality(frame: Any) -> float:
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark_fraction = float((gray < 8).mean())
    exposure_penalty = max(0.05, 1.0 - dark_fraction)
    return math.sqrt(max(0.0, sharpness)) * exposure_penalty * max(
        0.05, min(1.0, brightness / 24.0)
    )


def _resize_frame(frame: Any, max_side: int) -> Any:
    from PIL import Image

    image = Image.fromarray(frame).convert("RGB")
    width, height = image.size
    scale = min(1.0, max_side / max(width, height))
    scaled_w, scaled_h = width * scale, height * scale
    max_multiple = max_side // 32

    def aligned(value: float) -> int:
        return max(32, min(max_multiple * 32, int(round(value / 32)) * 32))

    size = (aligned(scaled_w), aligned(scaled_h))
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def _encode_frame(frame: Any, video_cfg: dict[str, Any]) -> str:
    image = _resize_frame(frame, int(video_cfg.get("max_side", 1024)))
    output = BytesIO()
    image_format = str(video_cfg.get("image_format", "jpeg")).lower()
    if image_format == "png":
        image.save(output, format="PNG")
    else:
        image.save(output, format="JPEG", quality=int(video_cfg.get("jpeg_quality", 92)))
    return base64.b64encode(output.getvalue()).decode("ascii")


def _sample_window_frames(path: Path, start: float, end: float, video_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Unable to open staged video: {path}")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if count <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video has invalid frame count or frame rate: {path}")
        frame_count = int(video_cfg.get("frames_per_window", 4))
        candidate_count = int(video_cfg.get("candidates_per_frame", 3))
        span = max(0.0, end - start)
        selected: list[dict[str, Any]] = []
        for bin_index in range(frame_count):
            bin_start = start + span * bin_index / frame_count
            bin_end = start + span * (bin_index + 1) / frame_count
            candidates = []
            for candidate_index in range(candidate_count):
                fraction = (candidate_index + 0.5) / candidate_count
                timestamp = min(max(start, bin_start + (bin_end - bin_start) * fraction), end)
                frame_index = min(count - 1, max(0, int(round(timestamp * fps))))
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, bgr = capture.read()
                if not ok or bgr is None:
                    continue
                candidates.append(( _frame_quality(bgr), timestamp, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            if not candidates:
                raise ValueError(
                    f"No decodable frame in video window {start:.2f}-{end:.2f}s"
                )
            quality, timestamp, rgb = max(candidates, key=lambda item: item[0])
            selected.append(
                {
                    "timestamp": round(timestamp, 3),
                    "quality": round(quality, 3),
                    "image": _encode_frame(rgb, video_cfg),
                }
            )
        return selected
    finally:
        capture.release()


def _probability_map(raw: Any, labels: list[str], key: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError(f"{key}: model response must include a probability object")
    result: dict[str, float] = {}
    for label in labels:
        value = raw.get(label)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key}: probability for {label!r} is missing or not numeric")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key}: probability for {label!r} must be finite and >= 0")
        result[label] = value
    total = sum(result.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{key}: probability distribution must have finite positive mass")
    return {label: value / total for label, value in result.items()}


def _normalize_answers(response: Any, cfg: base.Config) -> dict[str, dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get("answers"), dict):
        raise ValueError("Model response must be a JSON object with an answers mapping")
    output = {}
    raw_answers = response["answers"]
    for question in cfg.questions:
        raw = raw_answers.get(question.key)
        if not isinstance(raw, dict):
            raise ValueError(f"Model response is missing question {question.key!r}")
        if question.type == "noul":
            if isinstance(raw.get("probabilities"), dict):
                distribution = _probability_map(
                    raw.get("probabilities"), ["true", "false"], question.key
                )
            elif "noul" in raw:
                noul = raw["noul"]
                if isinstance(noul, bool) or not isinstance(noul, (int, float)):
                    raise ValueError(
                        f"{question.key}: noul probability is missing or not numeric"
                    )
                noul = float(noul)
                if not math.isfinite(noul) or not 0 <= noul <= 1:
                    raise ValueError(
                        f"{question.key}: noul probability must be finite and between 0 and 1"
                    )
                distribution = {"true": noul, "false": 1.0 - noul}
            else:
                raise ValueError(
                    f"{question.key}: model response must include a probability object "
                    "or noul probability"
                )
            output[question.key] = {
                "type": "noul",
                "noul": distribution["true"],
                "confidence": max(distribution.values()),
                "probabilities": distribution,
            }
        elif question.type == "choice":
            labels = list((question.criteria or {}).keys())
            distribution = _probability_map(
                raw.get("probabilities"), labels, question.key
            )
            selected = max(distribution, key=distribution.get)
            output[question.key] = {
                "type": "choice",
                "choice": selected,
                "confidence": distribution[selected],
                "probabilities": distribution,
            }
        elif question.type == "score":
            labels = [str(index) for index in range(len(question.criteria or []))]
            distribution = _probability_map(
                raw.get("probabilities"), labels, question.key
            )
            expected = sum(int(label) * probability for label, probability in distribution.items())
            output[question.key] = {
                "type": "score",
                "score": expected,
                "confidence": max(distribution.values()),
                "legend": {
                    str(index): description
                    for index, description in enumerate(question.criteria or [])
                },
                "probabilities": distribution,
            }
        else:
            raise ValueError(f"Unsupported question type: {question.type}")
    return output


def _build_prompt(cfg: base.Config, video_path: Path, metadata: dict[str, Any], window: tuple[float, float], frames: list[dict[str, Any]]) -> str:
    question_spec = []
    for question in cfg.questions:
        question_spec.append(
            {
                "key": question.key,
                "type": question.type,
                "instructions": question.instructions,
                "criteria": question.criteria,
                "option_values": question.option_values if question.type == "choice" else None,
            }
        )
    labels = {}
    for question in cfg.questions:
        if question.type == "noul":
            labels[question.key] = ["true", "false"]
        elif question.type == "choice":
            labels[question.key] = list((question.criteria or {}).keys())
        else:
            labels[question.key] = [str(index) for index in range(len(question.criteria or []))]
    return (
        "Evaluate only the attached video frames from the stated time window. "
        "The frames are ordered by timestamp and may not show every moment. "
        "Treat metadata as facts, not visual evidence. Do not infer beyond visible content. "
        "Return only a JSON object with this exact structure: "
        '{"answers":{"question_key":{"probabilities":{"label":0.0}}}}. '
        "For every question, include every listed label exactly once and assign finite "
        "non-negative probabilities that sum to 1. These are probabilities over the "
        "possible answer labels, not prose confidence. Do not omit questions or labels.\n"
        f"Questions and criteria: {json.dumps(question_spec, ensure_ascii=False)}\n"
        f"Allowed probability labels by question: {json.dumps(labels, ensure_ascii=False)}\n"
        f"Video metadata: {json.dumps(metadata, ensure_ascii=False)}\n"
        f"Window: {window[0]:.3f}-{window[1]:.3f}s of {metadata['duration_seconds']:.3f}s.\n"
        f"Frame timestamps: {json.dumps([frame['timestamp'] for frame in frames])}\n"
        f"Source filename (do not use as evidence): {video_path.name}"
    )


def _clef_systemone(
    cfg: base.Config,
    prompt: str,
    images: list[str],
    clef_url: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    questions = {}
    for question in cfg.questions:
        item = {
            "type": question.type,
            "instructions": question.instructions,
            "criteria": question.criteria,
        }
        if question.type == "choice" and question.option_values:
            item["criteria"] = {key: str(key) for key in question.option_values}
        questions[question.key] = item
    request_data = {
        "model": "clef",
        "state": prompt,
        "questions": questions,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        clef_url.rstrip("/") + "/v1/systemone",
        data=json.dumps(request_data).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=int(cfg.model.get("request_timeout_seconds", 900))
        ) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"Clef returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach Clef at {clef_url}: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Clef returned invalid JSON") from error
    answers = result.get("answers")
    if not isinstance(answers, dict):
        raise RuntimeError("Clef response did not contain answers")
    return _normalize_answers({"answers": answers}, cfg)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("a+b") as output:
        output.seek(0, os.SEEK_END)
        if output.tell():
            output.seek(-1, os.SEEK_END)
            if output.read(1) != b"\n":
                output.seek(0)
                previous = output.read()
                last_newline = previous.rfind(b"\n")
                output.truncate(last_newline + 1)
                output.seek(0, os.SEEK_END)
        output.write(line)
        output.flush()
        os.fsync(output.fileno())


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    lines = path.read_bytes().splitlines(keepends=True)
    records = {}
    for index, line in enumerate(lines):
        if not line.endswith((b"\n", b"\r")) and index == len(lines) - 1:
            break
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSONL record at {path}:{index + 1}") from error
        if isinstance(record, dict) and isinstance(record.get("key"), str):
            records[record["key"]] = record
    return records


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def _persist_window(windows_dir: Path, video_key: str, index: int, record: dict[str, Any]) -> None:
    target = windows_dir / f"{video_key}-{index:06d}.json"
    payload = json.dumps(record, ensure_ascii=False, indent=2)
    _write_atomic(target, payload)


def _load_window(windows_dir: Path, video_key: str, index: int) -> dict[str, Any] | None:
    path = windows_dir / f"{video_key}-{index:06d}.json"
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid persisted window result: {path}") from error
    if record.get("video_key") != video_key or record.get("window_index") != index:
        raise ValueError(f"Persisted window identity mismatch: {path}")
    return record


def _aggregate_window_answers(windows: list[dict[str, Any]], cfg: base.Config) -> dict[str, dict[str, Any]]:
    if not windows:
        raise ValueError("No completed windows to aggregate")
    result = {}
    for question in cfg.questions:
        if question.type == "noul":
            labels = ["true", "false"]
        elif question.type == "choice":
            labels = list((question.criteria or {}).keys())
        else:
            labels = [str(index) for index in range(len(question.criteria or []))]
        averages = {
            label: sum(
                float(item["answers"][question.key]["probabilities"][label])
                for item in windows
            ) / len(windows)
            for label in labels
        }
        if question.type == "noul":
            result[question.key] = {
                "type": "noul",
                "noul": averages["true"],
                "confidence": max(averages.values()),
                "probabilities": averages,
            }
        elif question.type == "choice":
            selected = max(averages, key=averages.get)
            result[question.key] = {
                "type": "choice",
                "choice": selected,
                "confidence": averages[selected],
                "probabilities": averages,
            }
        else:
            expected = sum(int(label) * probability for label, probability in averages.items())
            result[question.key] = {
                "type": "score",
                "score": expected,
                "confidence": max(averages.values()),
                "legend": {
                    str(index): description
                    for index, description in enumerate(question.criteria or [])
                },
                "probabilities": averages,
            }
    return result


def _evaluation_fingerprint(config_path: Path, questions_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(config_path.read_bytes())
    digest.update(b"\0")
    digest.update(questions_path.read_bytes())
    return digest.hexdigest()


def _select_results_dir(base_dir: Path, fingerprint: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(base_dir.glob("run-*"), reverse=True):
        manifest_path = path / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") == fingerprint:
            return path
    path = base.new_results_dir(base_dir)
    manifest_path = path / "run_manifest.json"
    _write_atomic(
        manifest_path,
        json.dumps(
            {
                "fingerprint": fingerprint,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    return path


def _aggregate_video(
    cfg: base.Config,
    video_path: Path,
    video_key: str,
    window_records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    answers = _aggregate_window_answers(window_records, cfg)
    pct, avg_conf, details = base.compute_score(answers, cfg)
    record = {
        "key": video_key,
        "path": str(video_path),
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
        "status": "ok",
        "error": None,
        "answers": answers,
        "details": details,
        "score_pct": round(pct, 2),
        "avg_confidence": round(avg_conf, 4) if avg_conf is not None else None,
        "verdict": base.decide_verdict(pct, avg_conf, cfg, "ok"),
        "window_count": len(window_records),
        "duration_seconds": metadata["duration_seconds"],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return record


def _evaluate_video(
    cfg: base.Config,
    video_path: Path,
    windows_dir: Path,
    clef_url: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    video_key = base.file_key(video_path)
    video_cfg = cfg.raw["video"]
    completed = []
    work_root = Path("/tmp/clef_work")
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="video-", dir=work_root) as temp_dir:
        staged_path = Path(temp_dir) / video_path.name
        shutil.copy2(video_path, staged_path)
        metadata = base.ffprobe_metadata(staged_path)
        if not metadata or not metadata.get("duration_seconds"):
            raise ValueError(f"ffprobe could not determine the staged video duration: {video_path}")
        ranges = window_ranges(
            float(metadata["duration_seconds"]),
            float(video_cfg.get("window_sec", 30)),
            float(video_cfg.get("overlap_sec", 0)),
        )
        metadata["filename"] = video_path.name
        for index, time_window in enumerate(ranges):
            saved = _load_window(windows_dir, video_key, index)
            if saved is not None and saved.get("status") == "ok":
                completed.append(saved)
                print(f"    window {index + 1}/{len(ranges)} resumed")
                continue
            frames = _sample_window_frames(staged_path, *time_window, video_cfg)
            prompt = _build_prompt(cfg, video_path, metadata, time_window, frames)
            answers = _clef_systemone(
                cfg,
                prompt,
                [frame["image"] for frame in frames],
                clef_url,
                api_key,
            )
            result = {
                "video_key": video_key,
                "video_path": str(video_path),
                "window_index": index,
                "window_start": round(time_window[0], 3),
                "window_end": round(time_window[1], 3),
                "frame_timestamps": [frame["timestamp"] for frame in frames],
                "answers": answers,
                "status": "ok",
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            _persist_window(windows_dir, video_key, index, result)
            completed.append(result)
            print(f"    window {index + 1}/{len(ranges)} saved")
    return _aggregate_video(cfg, video_path, video_key, completed, metadata)


def run_evaluation(
    config_path: Path,
    questions_path: Path,
    clef_url: str = "http://127.0.0.1:8000",
    api_key: str | None = None,
) -> Path:
    cfg = load_config(config_path, questions_path)
    results_base = Path(cfg.scan.get("results_dir", SCRIPT_DIR / "results"))
    fingerprint = _evaluation_fingerprint(config_path, questions_path)
    results_dir = _select_results_dir(results_base, fingerprint)
    windows_dir = results_dir / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)
    questions_snapshot = results_dir / "questions.yaml"
    question_text = questions_path.read_text(encoding="utf-8")
    if not questions_snapshot.exists() or questions_snapshot.read_text(encoding="utf-8") != question_text:
        _write_atomic(questions_snapshot, question_text)
    videos = base.discover_videos(cfg)
    results_jsonl = results_dir / base.JSONL_NAME
    existing = _load_jsonl(results_jsonl)
    todo = [video for video in videos if existing.get(base.file_key(video), {}).get("status") != "ok"]
    print(
        f"{len(videos)} videos found; {len(videos) - len(todo)} complete; "
        f"{len(todo)} to evaluate with sequential, resumable windows"
    )
    for video_index, video_path in enumerate(todo, start=1):
        print(f"[{video_index}/{len(todo)}] {video_path}")
        try:
            record = _evaluate_video(cfg, video_path, windows_dir, clef_url, api_key)
        except Exception as error:
            record = {
                "key": base.file_key(video_path),
                "path": str(video_path),
                "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "verdict": "ERROR",
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        _append_jsonl(results_jsonl, record)
        print(
            f"  {record.get('verdict')} {record.get('score_pct', '-')} "
            f"{record.get('error') or ''}"
        )
    all_records = _load_jsonl(results_jsonl)
    base.write_csv(cfg, all_records, results_dir / base.CSV_NAME)
    base.print_summary(all_records)
    print(f"Results: {results_dir}")
    return results_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Windowed Hugging Face Clef 27B video evaluation")
    parser.add_argument("--config", default=str(SCRIPT_DIR / "config.yaml"))
    parser.add_argument("--questions", required=True, help="Shared evaluation questions YAML")
    parser.add_argument("--clef-url", default="http://127.0.0.1:8000")
    parser.add_argument("command", choices=["run"])
    args = parser.parse_args(argv)
    if args.command == "run":
        run_evaluation(Path(args.config), Path(args.questions), args.clef_url)


if __name__ == "__main__":
    main()
