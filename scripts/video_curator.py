#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频筛选器 —— 使用本地 Cloudflare Clef-Flash 模型给视频打分。

子命令:
  run        扫描目录 → 调用本地 Clef-Flash → 加权评分 → 输出结果 (支持断点续扫)
  validate   按 Clef-Flash 使用规范体检 config.yaml (不调用模型)
  recompute  用缓存的原始答案重新评分 (不调用模型)
  list       列出将被扫描到的视频 (不花钱)

设计要点:
  * 同一视频的所有问题作为一个 schema, 由模型一次联合评估。
  * instructions 写完整自包含问句, 避免依赖问题 ID 补充含义。
  * choice 建议带 "other" 兜底项; score 等级 2~10 档、线性、相邻可区分。
  * 优先肯定式提问 ("是否有水印" 而不是 "是否没有水印")。
  * 置信度门槛: 平均置信度不足 → 升级为 REVIEW 而不是自动 KEEP/DISCARD。
  * 数字比较放代码里: ffprobe 提取时长/分辨率 → 命名桶 → 以文本发给模型。
  * 视频均匀采样为帧, 直接交给本地模型处理, 不上传到外部 API。
  * 断点续扫 + 原始答案落盘, 改权重后无需重新运行模型。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("缺少依赖 pyyaml: 请运行  pip install -r requirements.txt")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = APP_DIR / "results"

# 结果记录文件
JSONL_NAME = "results.jsonl"
CSV_NAME = "results.csv"


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class Question:
    key: str
    type: str  # noul / choice / score
    weight: float
    instructions: str
    criteria: Any = None
    option_values: Dict[str, float] = field(default_factory=dict)


@dataclass
class Config:
    raw: Dict[str, Any]
    model: Dict[str, Any]
    scan: Dict[str, Any]
    scoring: Dict[str, Any]
    duration_buckets: Dict[str, float]
    questions: List[Question]

    @classmethod
    def load(cls, path: Path, questions_path: Optional[Path] = None) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if questions_path is not None:
            with open(questions_path, "r", encoding="utf-8") as f:
                question_data = yaml.safe_load(f) or {}
            raw["questions"] = (
                question_data.get("questions", [])
                if isinstance(question_data, dict)
                else question_data
            )
        model = raw.get("model", {}) or {}
        scan = raw.get("scan", {}) or {}
        scoring = raw.get("scoring", {}) or {}
        db = raw.get("duration_buckets", {}) or {}
        questions: List[Question] = []
        for q in raw.get("questions", []) or []:
            questions.append(
                Question(
                    key=str(q["key"]),
                    type=str(q["type"]),
                    weight=float(q.get("weight", 0.0)),
                    instructions=str(q.get("instructions", "")).strip(),
                    criteria=q.get("criteria"),
                    option_values={k: float(v) for k, v in (q.get("option_values") or {}).items()},
                )
            )
        return cls(
            raw=raw,
            model=model,
            scan=scan,
            scoring=scoring,
            duration_buckets=db,
            questions=questions,
        )

# ---------------------------------------------------------------------------
# 最佳实践体检 (validate)
# ---------------------------------------------------------------------------
NEGATION_STARTS = (
    "is there no", "isn't", "is not", "does it not", "doesn't",
    "does not", "are there no", "aren't", "isn",
    "是否没有", "是否无", "没有", "无水印",
)


def validate_config(cfg: Config) -> List[str]:
    """返回警告列表; 每条对应文档 Best Practices 的一条规则。"""
    warns: List[str] = []

    if not cfg.questions:
        warns.append("questions 为空 —— 至少需要一个问题")
        return warns

    seen_keys = set()
    for q in cfg.questions:
        prefix = f"[{q.key}]"

        # key 合法性
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", q.key):
            warns.append(f"{prefix} key 需匹配 [A-Za-z0-9_-]+ 且 ≤64 字符")
        if q.key in seen_keys:
            warns.append(f"{prefix} key 重复")
        seen_keys.add(q.key)

        # instructions 完整自包含
        if len(q.instructions) < 20:
            warns.append(
                f"{prefix} instructions 过短 —— 请写完整、自包含的问句，不要只依赖问题 ID"
            )

        # 肯定式提问
        low = q.instructions.lower().lstrip()
        if any(low.startswith(n) for n in NEGATION_STARTS):
            warns.append(
                f"{prefix} 建议使用肯定式提问 (问「是否有…」), 在代码里用 1-p 处理否定"
            )

        if q.type == "noul":
            crit = q.criteria or {}
            if not crit.get("true_description") or not crit.get("false_description"):
                warns.append(
                    f"{prefix} noul 建议给出 criteria.true_description / false_description 界定含义"
                )

        elif q.type == "choice":
            crit = q.criteria or {}
            if not crit:
                warns.append(f"{prefix} choice 需要 criteria (选项→描述)")
            else:
                # 兜底项
                if not any(k.lower() in ("other", "others", "none") for k in crit):
                    warns.append(
                        f"{prefix} choice 建议加一个非位置性的兜底选项, 如 \"other\" (避免 \"none_of_the_above\", 会被字母序排到最前)"
                    )
                # 空描述
                for k, desc in crit.items():
                    if desc == "":
                        warns.append(
                            f"{prefix} 选项 {k!r} 描述为空 —— 仅当选项名自解释时才可留空"
                        )
                # 位置性 key
                for k in crit:
                    if k.lower() in ("none_of_the_above", "other_option", "last"):
                        warns.append(f"{prefix} 选项 key {k!r} 是位置性命名, 字母排序会错位")
                # option_values 完整性
                missing = [k for k in crit if k not in q.option_values]
                if missing:
                    warns.append(
                        f"{prefix} 选项 {missing} 缺少 option_values (默认按 0 计, 可能低估)"
                    )
                # 2~255 选项
                if not (2 <= len(crit) <= 255):
                    warns.append(f"{prefix} choice 选项数需在 2~255")

        elif q.type == "score":
            crit = q.criteria or []
            if not (2 <= len(crit) <= 255):
                warns.append(f"{prefix} score 等级数需在 2~255 (推荐 2~10)")
            elif len(crit) > 10:
                warns.append(f"{prefix} score 等级 >10 —— 文档推荐 2~10 档")
            for i, lvl in enumerate(crit):
                if not (isinstance(lvl, str) and lvl.strip()):
                    warns.append(f"{prefix} score 第 {i} 档描述为空")
            # 线性 & 相邻可区分: 检查相邻档是否重复
            for i in range(len(crit) - 1):
                if isinstance(crit[i], str) and isinstance(crit[i + 1], str) and crit[i] == crit[i + 1]:
                    warns.append(f"{prefix} score 第 {i} 与 {i+1} 档描述相同, 相邻档需明显可区分")

        else:
            warns.append(f"{prefix} type 应为 noul / choice / score, 当前 {q.type!r}")

        if not q.weight:
            warns.append(f"{prefix} weight 为 0 —— 该题不影响总分")

    # 权重方向提示
    if all(q.weight > 0 for q in cfg.questions):
        warns.append("所有权重都是正的 —— 若想惩罚某些特征, 给对应问题负权重")
    return warns


# ---------------------------------------------------------------------------
# 视频发现 / 元数据
# ---------------------------------------------------------------------------
def discover_videos(cfg: Config) -> List[Path]:
    exts = {e.lower().lstrip(".") for e in cfg.scan.get("extensions", [])}
    found: Dict[str, Path] = {}
    for d in cfg.scan.get("directories", []):
        root = Path(d).expanduser()
        if not root.is_dir():
            print(f"  (目录不存在, 跳过: {root})")
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower().lstrip(".") in exts:
                found[str(p.resolve())] = p.resolve()
    return sorted(found.values())


def file_key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path}|{st.st_mtime}|{st.st_size}".encode()).hexdigest()


def ffprobe_metadata(path: Path) -> Optional[Dict[str, Any]]:
    """用 ffprobe 提取时长与分辨率 (数字比较放代码里, 官方最佳实践)。"""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-show_entries", "format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=60, check=False,
        )
        data = json.loads(out.stdout or "{}")
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None

    meta: Dict[str, Any] = {}
    fmt = data.get("format", {}) or {}
    if fmt.get("duration"):
        try:
            meta["duration_seconds"] = float(fmt["duration"])
        except ValueError:
            pass
    streams = data.get("streams", []) or []
    if streams:
        s = streams[0]
        if s.get("width") and s.get("height"):
            meta["width"] = int(s["width"])
            meta["height"] = int(s["height"])
    return meta or None


def duration_bucket(seconds: float, cfg: Config) -> str:
    short = cfg.duration_buckets.get("short", 600)
    long_ = cfg.duration_buckets.get("long", 3600)
    if seconds < short:
        return "short"
    if seconds >= long_:
        return "long"
    return "medium"


def resolution_bucket(w: int, h: int) -> str:
    m = max(w, h)
    if m <= 640:
        return "sd"
    if m <= 1280:
        return "hd"
    if m <= 1920:
        return "fhd"
    return "uhd"


def build_text_block(cfg: Config, path: Path, meta: Optional[Dict[str, Any]]) -> str:
    """组装发给模型的文本 (只放问题需要的字段)。"""
    parts: List[str] = []
    if not cfg.scan.get("trust_filename", False):
        parts.append(
            "The filename may be misleading; judge the content from the actual "
            "video, not its name."
        )
    if cfg.scan.get("use_metadata", True) and meta:
        bits = []
        if meta.get("duration_seconds") is not None:
            d = meta["duration_seconds"]
            bits.append(f"duration_bucket={duration_bucket(d, cfg)}")
            bits.append(f"duration_seconds={int(d)}")
        if meta.get("width") and meta.get("height"):
            bits.append(f"resolution_bucket={resolution_bucket(meta['width'], meta['height'])}")
            bits.append(f"resolution={meta['width']}x{meta['height']}")
        if bits:
            parts.append(
                "Video metadata (already computed in code — treat these as facts, "
                "do not re-estimate them): " + ", ".join(bits) + "."
            )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 本地 Clef-Flash 视频输入
# ---------------------------------------------------------------------------
def load_video_frames(cfg: Config, path: Path):
    """Return uniformly sampled RGB frames and their original video positions."""
    try:
        import cv2
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("缺少 opencv-python-headless / numpy，无法解码视频") from e

    max_frames = max(1, int(cfg.model.get("max_frames", 8)))
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"无法打开视频: {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0:
            raise ValueError(f"视频没有可读取的帧: {path}")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法读取有效帧率，不能为视频帧生成时间戳: {path}")
        indexes = np.unique(
            np.linspace(0, frame_count - 1, num=min(max_frames, frame_count), dtype=int)
        )
        frames = []
        frame_indices = []
        for index in indexes:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok and frame is not None:
                frame_indices.append(int(index))
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not frames:
            raise ValueError(f"无法解码视频帧: {path}")
        metadata = {
            "total_num_frames": frame_count,
            "fps": fps,
            "duration": frame_count / fps,
            # Keep source positions for timestamps; do_sample_frames=False
            # prevents the processor from using them to resample this array.
            "frames_indices": frame_indices,
            "video_backend": "opencv",
        }
        return frames, metadata
    finally:
        capture.release()


def validate_video_metadata(metadata: Any, sampled_frame_count: int) -> None:
    """Validate original-video frame positions against video metadata."""
    if not isinstance(metadata, dict):
        raise ValueError("Clef-Flash video metadata must be a mapping")
    frame_indices = metadata.get("frames_indices")
    total_num_frames = metadata.get("total_num_frames")
    if not isinstance(frame_indices, list):
        raise ValueError("Clef-Flash video metadata must contain a list of sampled frame indices")
    if not isinstance(total_num_frames, int) or total_num_frames <= 0:
        raise ValueError("Clef-Flash video metadata must contain a positive total_num_frames")
    if len(frame_indices) != sampled_frame_count:
        raise ValueError(
            "Clef-Flash video metadata has "
            f"{len(frame_indices)} frame indices for {sampled_frame_count} sampled frames"
        )
    invalid = [
        index
        for index in frame_indices
        if not isinstance(index, int) or index < 0 or index >= total_num_frames
    ]
    if invalid:
        raise ValueError(
            "Clef-Flash video metadata contains frame indices outside the original "
            f"{total_num_frames}-frame video: {invalid[:8]}"
        )


def build_questions(cfg: Config) -> Dict[str, Dict[str, Any]]:
    qs: Dict[str, Dict[str, Any]] = {}
    for q in cfg.questions:
        obj: Dict[str, Any] = {"type": q.type, "instructions": q.instructions}
        if q.criteria is not None:
            obj["criteria"] = q.criteria
        qs[q.key] = obj
    return qs


def local_answers(
    cfg: Config,
    model: Any,
    processor: Any,
    path: Path,
    text: str,
    questions: Dict[str, Dict[str, Any]],
    inference_lock: Any = None,
) -> Dict[str, Dict[str, Any]]:
    import torch
    from joint_schema_model import collate_records, encode_record

    frames, video_metadata = load_video_frames(cfg, path)
    validate_video_metadata(video_metadata, len(frames))
    record = {
        "id": file_key(path),
        "state": text or "Evaluate the video content using the supplied questions.",
        "videos": [frames],
        "media_kwargs": {
            "video_metadata": [video_metadata],
            "do_sample_frames": False,
        },
        "questions": questions,
    }
    encoded = encode_record(
        processor.tokenizer,
        record,
        max_length=int(cfg.model.get("max_length", 16384)),
        max_state_tokens=int(cfg.model.get("max_state_tokens", 2048)),
        processor=processor,
    )
    device = next(model.parameters()).device
    with inference_lock or nullcontext(), torch.inference_mode():
        batch = collate_records([encoded], processor.tokenizer.pad_token_id, device)
        logits_by_question = model(batch)[0]

    if len(logits_by_question) != len(encoded.questions):
        raise RuntimeError("Clef-Flash returned an unexpected number of question logits")

    answers: Dict[str, Dict[str, Any]] = {}
    configured_questions = {question.key: question for question in cfg.questions}
    for encoded_question, logits in zip(encoded.questions, logits_by_question):
        probabilities = logits.float().softmax(dim=-1).cpu().tolist()
        distribution = dict(zip(encoded_question.option_ids, probabilities))
        if len(distribution) != len(encoded_question.option_ids):
            raise RuntimeError(f"Invalid option logits for {encoded_question.question_id}")
        selected = max(distribution, key=distribution.get)
        question = configured_questions[encoded_question.question_id]
        answer: Dict[str, Any] = {
            "type": question.type,
            "confidence": float(distribution[selected]),
        }
        if question.type == "noul":
            answer["noul"] = float(distribution.get("true", 0.0))
        elif question.type == "choice":
            answer["choice"] = selected
            answer["probabilities"] = distribution
        elif question.type == "score":
            answer["score"] = sum(
                int(option) * probability for option, probability in distribution.items()
            )
            answer["legend"] = {
                str(index): description
                for index, description in enumerate(question.criteria or [])
            }
            answer["probabilities"] = distribution
        else:
            raise ValueError(f"不支持的问题类型: {question.type}")
        answers[encoded_question.question_id] = answer
    return answers


# ---------------------------------------------------------------------------
# 评分
# ---------------------------------------------------------------------------
def normalize_value(q: Question, ans: Dict[str, Any]) -> float:
    """把某题答案归一化到 0~1。"""
    t = q.type
    if t == "noul":
        return float(ans.get("noul", 0.0) or 0.0)
    if t == "score":
        levels = len(q.criteria or [])
        maxidx = max(levels - 1, 1)
        return float(ans.get("score", 0.0) or 0.0) / maxidx
    if t == "choice":
        return float(q.option_values.get(ans.get("choice"), 0.0) or 0.0)
    return 0.0


def compute_score(answers: Dict[str, Dict[str, Any]], cfg: Config):
    """返回 (pct 0~100, avg_conf, per-question details)。"""
    raw_sum = 0.0
    denom = 0.0
    confs: List[float] = []
    details: Dict[str, Dict[str, Any]] = {}
    for q in cfg.questions:
        w = q.weight
        denom += abs(w)
        a = answers.get(q.key)
        if a is None:
            v = 0.0
            conf = None
        else:
            v = normalize_value(q, a)
            conf = a.get("confidence")
        raw_sum += w * v
        if conf is not None:
            confs.append(float(conf))
        details[q.key] = {
            "value": round(v, 4),
            "weight": w,
            "confidence": conf,
            "raw": a.get("noul") or a.get("score") or a.get("choice"),
        }
    final = (raw_sum / denom) if denom > 0 else 0.0  # [-1, 1]
    pct = (final + 1.0) / 2.0 * 100.0
    avg_conf = (sum(confs) / len(confs)) if confs else None
    return pct, avg_conf, details


def decide_verdict(pct: float, avg_conf: Optional[float], cfg: Config, status: str):
    s = cfg.scoring
    pass_t = float(s.get("pass_threshold", 75))
    review_t = float(s.get("review_threshold", 50))
    min_conf = float(s.get("min_confidence", 0.6))
    if status != "ok":
        return status.upper()
    if avg_conf is not None and avg_conf < min_conf:
        return "REVIEW"
    if pct >= pass_t:
        return "KEEP"
    if pct >= review_t:
        return "REVIEW"
    return "DISCARD"


# ---------------------------------------------------------------------------
# 单个视频评估
# ---------------------------------------------------------------------------
def evaluate_video(
    cfg: Config,
    model: Any,
    processor: Any,
    path: Path,
    questions: Dict[str, Dict[str, Any]],
    inference_lock: Any = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "key": file_key(path),
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "status": "ok",
        "error": None,
        "answers": {},
        "usage": None,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        meta = ffprobe_metadata(path) if cfg.scan.get("use_metadata", True) else None
        text = build_text_block(cfg, path, meta)
        record["answers"] = local_answers(
            cfg, model, processor, path, text, questions, inference_lock
        )

        pct, avg_conf, details = compute_score(record["answers"], cfg)
        record["score_pct"] = round(pct, 2)
        record["avg_confidence"] = round(avg_conf, 4) if avg_conf is not None else None
        record["details"] = details
        record["verdict"] = decide_verdict(pct, avg_conf, cfg, record["status"])
    except Exception as e:
        record["status"] = "error"
        record["verdict"] = "ERROR"
        record["error"] = f"{type(e).__name__}: {e}"
    return record


# ---------------------------------------------------------------------------
# 结果文件 (jsonl 为事实来源, csv 为人读视图)
# ---------------------------------------------------------------------------
def load_records(jsonl: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not jsonl.exists():
        return records
    with open(jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[rec.get("key")] = rec
    return records


def append_records(jsonl: Path, new_records: List[Dict[str, Any]]) -> None:
    if not new_records:
        return
    with open(jsonl, "a", encoding="utf-8") as f:
        for r in new_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def rewrite_jsonl(jsonl: Path, records: Dict[str, Dict[str, Any]]) -> None:
    with open(jsonl, "w", encoding="utf-8") as f:
        for r in records.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(cfg: Config, records: Dict[str, Dict[str, Any]], csv_path: Path) -> None:
    order = {"KEEP": 0, "REVIEW": 1, "DISCARD": 2, "BLOCKED": 3, "ERROR": 4}
    rows = sorted(records.values(), key=lambda r: (order.get(r.get("verdict", "ERROR"), 9), -(r.get("score_pct") or 0)))
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        header = ["file", "verdict", "score_pct", "avg_confidence", "size_mb", "status", "error"]
        for q in cfg.questions:
            header.append(f"{q.key}_value")
            header.append(f"{q.key}_confidence")
        w.writerow(header)
        for r in rows:
            details = r.get("details", {}) or {}
            row = [
                r.get("path"),
                r.get("verdict"),
                r.get("score_pct"),
                r.get("avg_confidence"),
                r.get("size_mb"),
                r.get("status"),
                r.get("error"),
            ]
            for q in cfg.questions:
                d = details.get(q.key, {}) or {}
                row.append(d.get("value"))
                row.append(d.get("confidence"))
            w.writerow(row)


def print_summary(records: Dict[str, Dict[str, Any]], top: int = 10) -> None:
    counts: Dict[str, int] = {}
    for r in records.values():
        counts[r.get("verdict", "UNKNOWN")] = counts.get(r.get("verdict", "UNKNOWN"), 0) + 1
    print("\n" + "=" * 70)
    print(f"共评估 {len(records)} 个视频  " + "  ".join(f"{k}:{v}" for k, v in sorted(counts.items())))
    print("=" * 70)

    def line(r):
        return (
            f"  {r.get('score_pct', '-'):>6}  {r.get('verdict','?'):<8} "
            f"{Path(r.get('path','')).name[:50]:<50} {r.get('size_mb','-')}MB"
        )

    keeps = sorted(
        [r for r in records.values() if r.get("verdict") == "KEEP"],
        key=lambda r: -(r.get("score_pct") or 0),
    )
    reviews = [r for r in records.values() if r.get("verdict") == "REVIEW"]
    discards = sorted(
        [r for r in records.values() if r.get("verdict") == "DISCARD"],
        key=lambda r: (r.get("score_pct") or 0),
    )
    if keeps:
        print(f"\n[KEEP] 值得存入硬盘 ({len(keeps)}):")
        for r in keeps[:top]:
            print(line(r))
        if len(keeps) > top:
            print(f"  ... 其余 {len(keeps)-top} 个见 results.csv")
    if reviews:
        print(f"\n[REVIEW] 需人工复核 ({len(reviews)}):")
        for r in reviews[:top]:
            print(line(r))
    if discards:
        print(f"\n[DISCARD] 建议删除 ({len(discards)}, 显示得分最低的 {min(top, len(discards))}):")
        for r in discards[:top]:
            print(line(r))


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def cmd_list(cfg: Config, args) -> None:
    vids = discover_videos(cfg)
    total_mb = sum(v.stat().st_size for v in vids) / (1024 * 1024)
    print(f"发现 {len(vids)} 个视频, 共 {total_mb:.1f} MB")
    for v in vids:
        print(f"  {v.stat().st_size/(1024*1024):>8.1f} MB  {v}")


def cmd_validate(cfg: Config, args) -> None:
    warns = validate_config(cfg)
    if not warns:
        print("✅ 配置通过最佳实践体检, 无警告")
    else:
        print(f"⚠️  {len(warns)} 条警告 (对照文档 Best Practices):")
        for w in warns:
            print(f"  - {w}")
    sys.exit(0 if not args.strict else (1 if warns else 0))


def cmd_recompute(cfg: Config, args) -> None:
    results_dir = Path(args.results_dir) if args.results_dir else latest_results_dir(
        Path(cfg.scan.get("results_dir", DEFAULT_RESULTS_DIR))
    )
    jsonl = results_dir / JSONL_NAME
    records = load_records(jsonl)
    if not records:
        sys.exit(f"没有找到已缓存结果: {jsonl} (先运行 run)")
    changed = 0
    for r in records.values():
        if r.get("status") == "ok" and r.get("answers"):
            pct, avg_conf, details = compute_score(r["answers"], cfg)
            r["score_pct"] = round(pct, 2)
            r["avg_confidence"] = round(avg_conf, 4) if avg_conf is not None else None
            r["details"] = details
            r["verdict"] = decide_verdict(pct, avg_conf, cfg, r["status"])
            changed += 1
    rewrite_jsonl(jsonl, records)
    write_csv(cfg, records, results_dir / CSV_NAME)
    print(f"已按当前配置重新评分 {changed} 个视频 (未调用模型)")
    print_summary(records, top=args.top)


def load_local_model(cfg: Config):
    """Load the configured Clef release in BF16 for the standalone CLI."""
    try:
        import torch
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "缺少 torch / huggingface_hub; 请运行 pip install -r requirements.txt"
        ) from e

    model_id = cfg.model.get("id", "Cloudflare/clef-flash")
    model_path = snapshot_download(repo_id=model_id)
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    from joint_schema_model import load_release_model

    return load_release_model(
        model_path,
        device=cfg.model.get("device", "cuda"),
        dtype=torch.bfloat16,
    )


def new_results_dir(base_dir: Path) -> Path:
    """Create a unique, date-stamped directory for one independent evaluation."""
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = 1
    while True:
        name = f"run-{stamp}" if suffix == 1 else f"run-{stamp}-{suffix - 1:02d}"
        candidate = base_dir / name
        try:
            candidate.mkdir()
        except FileExistsError:
            suffix += 1
            continue
        return candidate


def latest_results_dir(base_dir: Path) -> Path:
    """Use an explicitly populated result directory or the most recent run."""
    if (base_dir / JSONL_NAME).is_file():
        return base_dir
    runs = sorted(
        (path for path in base_dir.glob("run-*") if path.is_dir()),
        key=lambda path: path.name,
    )
    return runs[-1] if runs else base_dir


def cmd_run(
    cfg: Config,
    args,
    model: Any = None,
    processor: Any = None,
    inference_lock: Any = None,
) -> None:
    if model is None or processor is None:
        model, processor = load_local_model(cfg)
    results_dir = Path(args.results_dir) if args.results_dir else new_results_dir(
        Path(cfg.scan.get("results_dir", DEFAULT_RESULTS_DIR))
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl = results_dir / JSONL_NAME

    questions = build_questions(cfg)

    vids = discover_videos(cfg)
    done = load_records(jsonl)

    def _finished(rec: Dict[str, Any]) -> bool:
        # 只有终态才算"已完成"; error 视为未完成, 重跑时自动重试
        return rec.get("status") == "ok"

    todo = [v for v in vids if not _finished(done.get(file_key(v), {}))]
    print(
        f"共 {len(vids)} 个视频, 已完成 {len(vids)-len(todo)}, "
        f"本次评估 {len(todo)} 个 (error 状态会自动重试)"
    )
    if not todo:
        write_csv(cfg, done, results_dir / CSV_NAME)
        print_summary(done, top=args.top)
        return

    concurrency = max(1, int(cfg.scan.get("concurrency", 4)))
    write_lock = threading.Lock()
    inference_lock = inference_lock or threading.Lock()
    new_records: List[Dict[str, Any]] = []

    def work(path: Path):
        rec = evaluate_video(cfg, model, processor, path, questions, inference_lock)
        with write_lock:
            new_records.append(rec)
            done[rec["key"]] = rec
            append_records(jsonl, [rec])  # 边算边落盘, 中断可续
            print(
                f"  [{len(new_records):>3}/{len(todo)}] {rec.get('verdict','?'):<8} "
                f"{rec.get('score_pct','-'):>6}  {Path(path).name[:48]}  "
                f"{rec.get('error') or ''}"
            )

    print(f"本地模型推理，并发={concurrency}，结果写入 {results_dir}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(work, p) for p in todo]
        for _ in as_completed(futs):
            pass
    dt = time.time() - t0

    all_records = load_records(jsonl)
    write_csv(cfg, all_records, results_dir / CSV_NAME)
    print(f"\n用时 {dt:.0f}s, 累计 {len(all_records)} 条结果")
    print_summary(all_records, top=args.top)


# ---------------------------------------------------------------------------
def main(
    argv: Optional[List[str]] = None,
    model: Any = None,
    processor: Any = None,
    inference_lock: Any = None,
) -> None:
    # Windows 控制台默认 GBK, 统一切到 UTF-8 以便打印中文/emoji
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.encoding and stream.encoding.lower() not in ("utf-8", "utf8"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="视频筛选器 (local Clef-Flash)")
    ap.add_argument("--config", default=str(APP_DIR / "config.yaml"), help="配置文件路径")
    ap.add_argument(
        "--questions",
        default=None,
        help="问题/权重 YAML 文件 (默认使用 config 同目录的 questions.yaml)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="扫描并评估视频")
    p_run.add_argument("--results-dir", default=None)
    p_run.add_argument("--top", type=int, default=10)

    p_val = sub.add_parser("validate", help="按 Clef-Flash 使用规范体检配置")
    p_val.add_argument("--strict", action="store_true", help="有警告则退出码 1")

    p_rec = sub.add_parser("recompute", help="用缓存答案重新评分 (不调用模型)")
    p_rec.add_argument("--results-dir", default=None)
    p_rec.add_argument("--top", type=int, default=10)

    p_list = sub.add_parser("list", help="列出将被扫描的视频")

    args = ap.parse_args(argv)
    config_path = Path(args.config)
    questions_path = Path(args.questions) if args.questions else config_path.with_name("questions.yaml")
    cfg = Config.load(
        config_path,
        questions_path=questions_path if questions_path.is_file() else None,
    )

    if args.cmd == "run":
        cmd_run(cfg, args, model=model, processor=processor, inference_lock=inference_lock)
    elif args.cmd == "validate":
        cmd_validate(cfg, args)
    elif args.cmd == "recompute":
        cmd_recompute(cfg, args)
    elif args.cmd == "list":
        cmd_list(cfg, args)


if __name__ == "__main__":
    main()
