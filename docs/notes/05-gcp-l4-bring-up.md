# 05 — Second Studio on GCP: L4 at half the price, first try

*2026-09-27 · Studio `inference-devbox-gcp` (cloud `gcp-lightning-public-prod`)*

## Why
L4 on GCP lists at **0.79 credits/h** vs 1.68 on AWS, and GCP has a **2×L4** machine (2.37/h) — see
[compute-strategy §1b](../compute-strategy.md). A Studio is bound to one cloud, so we created a second one.

## Steps (all scripted)
```bash
python scripts/studio.py --studio inference-devbox-gcp create --cloud GCP
python scripts/studio.py --studio inference-devbox-gcp start --machine CPU
lightning ssh configure --name inference-devbox-gcp --teamspace <owner>/<teamspace>   # personal key
ssh -A inference-devbox-gcp 'ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts; git clone …'
MODELS=Qwen/Qwen2.5-0.5B-Instruct bash scripts/setup_studio.sh      # lightest model only
python scripts/studio.py --studio inference-devbox-gcp stop           # stop = reliable disk flush (~8 min)
python scripts/studio.py --studio inference-devbox-gcp start --machine L4
bash scripts/smoke_test.sh
```
Setup ran cleanly the first time — all six fixes from note 03 carried over.

## Result — smoke test passed on the first L4 start
| | AWS L4 (26/09) | GCP L4 (27/09) |
|---|---|---|
| price | 1.68/h | **0.79/h** |
| stage venv / preflight | 27 s / 25 s | 59 s / 50 s |
| server ready | ~30 s | ~1 min 50 s (fresh Studio, empty kernel caches) |
| c=1 median TPOT · tok/s | 4.6 ms · 211 | 4.7 ms · 207 |
| c=16 median TPOT · tok/s | 5.3 ms · 1661 | 5.4 ms · 1376 |

- Same GPU behaviour (TPOT within 2 %); c=16 throughput varies run to run on both clouds (AWS 1661–2003).
- Startup is 1–2 min slower on GCP (slower disk reads; cold caches on a new Studio).
- Driver 580.173.02, CUDA 13; Docker `--gpus all` works on GCP too.
- **Stop → start** makes files written on CPU reliably visible on the GPU machine (no guessing sync lag).
- Results: `results/explore/20260927-0345_smoke_NVIDIA-L4/` (still on the GCP Studio disk — copy next session).

## Decision
GCP L4 is the default GPU from now on; the AWS Studio stays as fallback (free CPU for editing).
