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
- Original frame rate, total frame count, and sampled frame indices are passed
  as video metadata so the processor can construct correct frame timestamps
- Model: `Cloudflare/clef-flash`, BF16, 16K input limit

Edit `config.yaml` to change the scan directories, supported extensions,
sampling, questions, weights, or thresholds. Video files are read-only.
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
python scripts/video_curator.py --config scripts/config.yaml recompute
```

`run` retries records with `error` status and skips completed files.
`recompute` recalculates scores from cached answers without running the model.
Results are written under the configured `scan.results_dir`.

The default model weights require about 20 GB in BF16; longer inputs and
video processing need additional GPU memory.
