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
- Original frame rate and total frame count are passed with sample-relative
  frame indices, so the processor indexes the sampled frame array safely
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
`LLM_API_KEY`. Saving in the website immediately writes the questions/weights
to Drive. The notebook's first evaluation cell waits for the website's run
button; `web_response_poller.py` waits for and claims that request, then
`curator_runner.py` snapshots its exact questions/weights and invokes
`video_curator.py` in-process with the already-loaded model. The notebook runs
these modules in separate cells, so progress and errors remain visible there.

If Colab reports a frame index outside the sampled frame array (for example,
index 15 with 8 sampled frames), it is running stale curator code: current code
uses sample-relative indices. Restart the Colab runtime and run the notebook
cells from the beginning so both the downloaded script and imported module are
fresh. The notebook reports their SHA-256 values and detects a download/import
mismatch before evaluation; the curator also rejects invalid indices with an
actionable error instead of exposing a low-level indexing exception.

The default model weights require about 20 GB in BF16; longer inputs and
video processing need additional GPU memory.
