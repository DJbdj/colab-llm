# Clef-Flash video curator

This is the supplied `video_curator.py` workflow adapted to run the local
Cloudflare Clef-Flash model. It keeps the original `run`, `list`, `validate`,
and `recompute` commands, weighted scoring, resumable JSONL results, and CSV
output. It does not call Gemini or upload videos to a remote inference API.

The Colab notebook loads Clef-Flash once, establishes the tunnel, then invokes
this source in-process with the already-loaded model. Running `video_curator.py
run` directly also loads the model locally in BF16.

## Colab defaults

- Input: `/content/drive/MyDrive/HDD备份`
- Results: `/content/drive/MyDrive/Clef-Flash-results`
- Video extensions: MP4, M4V, MOV, AVI, FLV, WebM, WMV, 3GP, MPG, MPEG
- Up to 8 uniformly sampled frames per video
- Original frame rate, total frame count, and source-video frame positions are
  passed with frame resampling disabled, preserving timestamps without
  re-indexing the sampled frame array
- The Colab notebook prints the downloaded and imported source SHA-256 and
  refuses to evaluate if the source file changed after it was imported
- Model: `Cloudflare/clef-flash`, BF16, 16K input limit

`config.yaml` contains runtime/model/scanning/scoring settings;
`questions.yaml` contains only evaluation questions and weights. In Colab,
`MyDrive/Clef-Flash-questions.yaml` takes precedence when present, otherwise
the repository's `questions.yaml` is used. The authenticated settings page
can edit and save that file directly to Drive.

Each run writes to a separate date-stamped directory under the configured
`scan.results_dir` (for example `run-20261216-060240`). Video files are
read-only.
Clef-Flash receives sampled frames, not audio; the quality question therefore
scores visuals only.

## Commands

Install dependencies in a Colab GPU runtime:

```bash
pip install -r scripts/requirements.txt
```

Then run from the repository root:

```bash
python scripts/video_curator.py --config scripts/config.yaml validate
python scripts/video_curator.py --config scripts/config.yaml list
python scripts/video_curator.py --config scripts/config.yaml run
python scripts/video_curator.py --config scripts/config.yaml --questions scripts/questions.yaml validate
python scripts/video_curator.py --config scripts/config.yaml --questions scripts/questions.yaml run
python scripts/video_curator.py --config scripts/config.yaml --questions scripts/questions.yaml recompute
```

`run` retries records with `error` status and skips completed files.
Each `run` creates a uniquely named result directory. `recompute` recalculates
scores from cached answers in the latest run directory (or the directory passed
with `--results-dir`) without running the model.

In the Colab notebook, the configuration website listens on port 9178. For a
fixed Cloudflare Tunnel, configure `CF_WEB_HOSTNAME` as a Public Hostname
routed to `http://localhost:9178`; the website and API use the notebook's
`LLM_API_KEY`. The page provides both a visual editor for question types,
weights, instructions, and criteria and a synchronized raw-YAML editor. Either
view can be edited directly; saving validates the settings and writes the YAML
to Drive. The notebook's first evaluation cell waits for the website's run
button; `web_response_poller.py` waits for and claims that request, then
`curator_runner.py` snapshots its exact questions/weights and invokes
`video_curator.py` in-process with the already-loaded model. The notebook runs
these modules in separate cells, so progress and errors remain visible there.
Lines such as `INFO: ... "GET /api/status"` come from Uvicorn's access logger
while the page polls run status, not from `video_curator.py`; the notebook
keeps Uvicorn's normal service and access logs enabled.

If Colab reports an `IndexError` such as index 15 with an 8-frame array, an
older curator version is passing original-video frame positions to a processor
that then tries to index the already-sampled frame array with those positions.
The current curator keeps the source positions for timestamps and explicitly
disables processor-side resampling. Restart the Colab runtime and run the
notebook cells from the beginning to load the updated source; the notebook
reports source SHA-256 values and detects if the source file changed after the
curator module was loaded. Error-status videos are retried on the next run.

The default model weights require about 20 GB in BF16; longer inputs and
video processing need additional GPU memory.

## Hugging Face Clef 27B video evaluator

`clef_27b/clef_27b_curator.py` is the high-fidelity, time-window evaluator used
by `notebooks/14_serve_clef_27b.ipynb`. Its runtime settings live in
`scripts/clef_27b/config.yaml`; question definitions and weights are isolated
in `scripts/clef_27b/questions.yaml` (or the separate
`MyDrive/Clef-27B-questions.yaml` override), so the 9B settings are not read
or modified.

On Colab, the notebook downloads `Cloudflare/clef` with
`huggingface_hub.snapshot_download`, loads it through the release's
`joint_schema_model`, and starts a Bearer-protected `/v1/systemone` service.
Evaluation itself calls that local endpoint with the 27B question schema.
The editor accepts custom type strings for configuration; evaluation supports
`bool`, `noul`, `choice`, and `score`. The `bool` alias is translated to
SystemOne's `noul` boolean type.

Each video is copied from Drive to `/tmp/clef_work/` before `ffprobe` or frame
decoding. Windows cover the full duration in order, and each window's selected
frames and probability distributions are persisted atomically under
`<results>/run-*/windows/`. Re-running with unchanged config and questions
resumes missing windows in the matching run; changing either starts a separate
run. Completed videos are aggregated into `results.jsonl` and `results.csv`.

Defaults are 30-second windows, no overlap, four frames per window, 1024px
maximum side, 32px alignment, and JPEG quality 92. Configure these under the
`video` section of `scripts/clef_27b/config.yaml`. `image_format: png` enables
lossless encoding. The notebook copies each source video locally, processes
windows sequentially, then removes the temporary video.

The categorical probabilities are estimates generated in the model's JSON
response; they are not Clef-Flash 9B's native schema logits. If decisions
require calibrated probabilities, calibrate against labeled examples and keep
low-confidence records for manual review.

For a local Clef service, install `scripts/clef_27b/requirements.txt` and run
from the repository root:

```bash
python scripts/clef_27b/clef_27b_curator.py \
  --config scripts/clef_27b/config.yaml \
  --questions scripts/clef_27b/questions.yaml run
```
