# Runbook — One Lightning GPU session

Every session follows the same loop so credits are never wasted. Free-tier Studios restart every **4 h**.

## Before (laptop, free)
1. Code is committed and pushed — the Studio pulls from GitHub, not from your laptop.
2. Know what you'll run and roughly how long. > 20 min GPU → write the estimate down first.
3. Check credit balance in the Lightning UI (top right) → note it for the compute log.

## Start
```bash
make studio-status            # expect: Stopped
make studio-start             # L4 by default; MACHINE=CPU for cheap setup/downloads
```

## Work (inside the Studio: browser terminal / VS Code, or `python scripts/studio.py exec "<cmd>"`)
```bash
nvidia-smi                    # record GPU + driver
git pull
tmux new -s run               # long runs survive a disconnected terminal
# ... run the experiment; results are written incrementally into results/
git add results/ && git commit -m "results: <exp>" && git push
```

## Stop — never skip
```bash
make studio-stop
make studio-status            # expect: Stopped
```
Then add a row to [docs/compute-log.md](../compute-log.md): date, GPU, hours, credits before → after, what was done.

## If something goes wrong
- Studio restarted mid-run → re-run the same command; scripts skip configs whose results already exist.
- `Authentication failed` → `LIGHTNING_PROJECT_KEY` in `.env` is wrong/revoked, or the key's budget is exhausted.
