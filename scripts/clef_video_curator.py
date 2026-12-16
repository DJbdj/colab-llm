#!/usr/bin/env python3
"""Score Drive videos locally with the native Cloudflare Clef-Flash model."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from _thread import LockType
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for section in ("model", "scan", "scoring"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing or invalid config section: {section}")
    if not isinstance(config.get("questions"), list) or not config["questions"]:
        raise ValueError("config.questions must contain at least one question")
    for question in config["questions"]:
        if question.get("type") == "choice" and not question.get("option_values"):
            raise ValueError(f"choice question {question.get('key')!r} needs option_values")
    if int(config["scan"].get("max_frames", 8)) < 1:
        raise ValueError("scan.max_frames must be at least 1")
    return config


def discover_videos(root: str | Path, extensions: list[str]) -> list[Path]:
    directory = Path(root).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"Video source directory does not exist: {directory}")
    allowed = {extension.lower().lstrip(".") for extension in extensions}
    return sorted(
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower().lstrip(".") in allowed
    )


def _file_key(path: Path) -> str:
    stat = path.stat()
    identity = f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _load_frames(path: Path, max_frames: int) -> tuple[list[Any], float | None]:
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video: {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        duration = frame_count / fps if frame_count > 0 and fps > 0 else None
        if frame_count <= 0:
            raise ValueError(f"Video has no readable frame count: {path}")

        indexes = np.unique(
            np.linspace(0, frame_count - 1, num=min(max_frames, frame_count), dtype=int)
        )
        frames = []
        for index in indexes:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not frames:
            raise ValueError(f"Could not decode any video frames: {path}")
        return frames, duration
    finally:
        capture.release()


def _question_schema(questions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    schema = {}
    for question in questions:
        key = str(question["key"])
        item = {
            "type": str(question["type"]),
            "instructions": str(question["instructions"]),
        }
        if question.get("criteria") is not None:
            item["criteria"] = question["criteria"]
        schema[key] = item
    return schema


def _evaluate(
    model: Any,
    processor: Any,
    path: Path,
    config: dict[str, Any],
    questions: dict[str, dict[str, Any]],
    inference_lock: LockType | None = None,
) -> dict[str, Any]:
    import torch
    from joint_schema_model import collate_records, encode_record

    scan = config["scan"]
    frames, duration = _load_frames(path, int(scan.get("max_frames", 8)))
    state: dict[str, Any] = {"task": "Evaluate the video content using the supplied questions."}
    if duration is not None:
        state["duration_seconds"] = round(duration, 2)

    encoded = encode_record(
        processor.tokenizer,
        {
            "id": _file_key(path),
            "state": state,
            "videos": [frames],
            "questions": questions,
        },
        max_length=int(config["model"].get("max_length", 16384)),
        max_state_tokens=int(config["model"].get("max_state_tokens", 2048)),
        processor=processor,
    )
    device = next(model.parameters()).device
    batch = collate_records([encoded], processor.tokenizer.pad_token_id, device)
    with inference_lock or nullcontext(), torch.inference_mode():
        logits_by_question = model(batch)[0]

    answers: dict[str, dict[str, Any]] = {}
    for encoded_question, logits in zip(encoded.questions, logits_by_question):
        probabilities = logits.float().softmax(dim=-1).cpu().tolist()
        distribution = dict(zip(encoded_question.option_ids, probabilities))
        selected = max(distribution, key=distribution.get)
        question_type = str(questions[encoded_question.question_id]["type"])
        answer: dict[str, Any] = {
            "type": question_type,
            "confidence": float(distribution[selected]),
            "probabilities": distribution,
        }
        if question_type == "noul":
            answer["noul"] = float(distribution.get("true", 0.0))
        elif question_type == "choice":
            answer["choice"] = selected
        elif question_type == "score":
            expected = sum(int(option) * probability for option, probability in distribution.items())
            answer["score"] = expected
        answers[encoded_question.question_id] = answer

    score, confidence, details = compute_score(answers, config)
    return {
        "key": _file_key(path),
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "status": "ok",
        "error": None,
        "answers": answers,
        "score_pct": round(score, 2),
        "avg_confidence": round(confidence, 4) if confidence is not None else None,
        "details": details,
        "verdict": decide_verdict(score, confidence, config),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def compute_score(
    answers: dict[str, dict[str, Any]], config: dict[str, Any]
) -> tuple[float, float | None, dict[str, dict[str, Any]]]:
    raw_sum = 0.0
    denominator = 0.0
    confidences = []
    details = {}

    for question in config["questions"]:
        key = question["key"]
        weight = float(question.get("weight", 0))
        answer = answers.get(key, {})
        question_type = question["type"]
        if question_type == "noul":
            value = float(answer.get("noul", 0.0))
            raw_value: Any = answer.get("noul")
        elif question_type == "choice":
            value = float((question.get("option_values") or {}).get(answer.get("choice"), 0.0))
            raw_value = answer.get("choice")
        elif question_type == "score":
            max_index = max(len(question["criteria"]) - 1, 1)
            raw_value = float(answer.get("score", 0.0))
            value = raw_value / max_index
        else:
            raise ValueError(f"Unsupported question type {question_type!r} for {key}")

        confidence = answer.get("confidence")
        if confidence is not None:
            confidences.append(float(confidence))
        raw_sum += weight * value
        denominator += abs(weight)
        details[key] = {
            "value": round(value, 4),
            "weight": weight,
            "confidence": confidence,
            "raw": raw_value,
        }

    normalized = raw_sum / denominator if denominator else 0.0
    score = (normalized + 1.0) / 2.0 * 100.0
    average_confidence = sum(confidences) / len(confidences) if confidences else None
    return score, average_confidence, details


def decide_verdict(score: float, confidence: float | None, config: dict[str, Any]) -> str:
    scoring = config["scoring"]
    if confidence is not None and confidence < float(scoring.get("min_confidence", 0.60)):
        return "REVIEW"
    if score >= float(scoring.get("pass_threshold", 75)):
        return "KEEP"
    if score >= float(scoring.get("review_threshold", 50)):
        return "REVIEW"
    return "DISCARD"


def _load_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print("忽略一条损坏的 JSONL 记录；其文件将在下一次扫描时重试")
                continue
            records[record["key"]] = record
    return records


def _write_csv(records: dict[str, dict[str, Any]], path: Path) -> None:
    ordered = sorted(
        records.values(),
        key=lambda record: (
            {"KEEP": 0, "REVIEW": 1, "DISCARD": 2, "ERROR": 3}.get(
                record.get("verdict", "ERROR"), 4
            ),
            -(record.get("score_pct") or 0),
        ),
    )
    question_keys = sorted(
        {
            key
            for record in ordered
            for key in (record.get("details") or {})
        }
    )
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["file", "verdict", "score_pct", "avg_confidence", "size_mb", "status", "error"]
            + [field for key in question_keys for field in (f"{key}_value", f"{key}_confidence")]
        )
        for record in ordered:
            row = [
                record.get("path"),
                record.get("verdict"),
                record.get("score_pct"),
                record.get("avg_confidence"),
                record.get("size_mb"),
                record.get("status"),
                record.get("error"),
            ]
            for key in question_keys:
                detail = (record.get("details") or {}).get(key, {})
                row.extend([detail.get("value"), detail.get("confidence")])
            writer.writerow(row)


def run_batch(
    model: Any,
    processor: Any,
    config_path: str | Path,
    inference_lock: LockType | None = None,
) -> dict[str, int]:
    config = load_config(config_path)
    scan = config["scan"]
    videos = discover_videos(scan["root"], scan["extensions"])
    results_dir = Path(scan["results_dir"]).expanduser()
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / "results.jsonl"
    records = _load_records(jsonl_path)
    questions = _question_schema(config["questions"])
    todo = [
        path
        for path in videos
        if records.get(_file_key(path), {}).get("status") != "ok"
    ]
    print(f"发现 {len(videos)} 个视频；已完成 {len(videos) - len(todo)} 个；本次处理 {len(todo)} 个")

    for index, path in enumerate(todo, start=1):
        key = _file_key(path)
        try:
            record = _evaluate(model, processor, path, config, questions, inference_lock)
        except Exception as error:
            record = {
                "key": key,
                "path": str(path),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "answers": {},
                "verdict": "ERROR",
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        records[key] = record
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        print(
            f"[{index}/{len(todo)}] {record['verdict']:<8} "
            f"{record.get('score_pct', '-'):>6}  {path.name}  "
            f"{record.get('error') or ''}"
        )

    _write_csv(records, results_dir / "results.csv")
    counts: dict[str, int] = {}
    for record in records.values():
        verdict = record.get("verdict", "ERROR")
        counts[verdict] = counts.get(verdict, 0) + 1
    print(f"结果已写入 {results_dir}: {counts}")
    return counts
