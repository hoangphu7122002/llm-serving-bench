#!/usr/bin/env bash
# lmcache_setup.sh VENV — OPTIONAL: LMCache into the box's existing vLLM venv WITHOUT moving any installed package
# (plan l40s-box-vllm-offload-lmcache, 42e). Run by `make box ARGS="setup --engine lmcache"` (CPU, ~2 min).
# How: every package already in VENV is written as a constraint (`uv pip freeze`), so the resolver may only ADD
#   packages; binary wheels only (no CUDA build on the shared box). If LMCache needs another torch / vllm, the
#   resolution fails and nothing is installed.
# Fails soft: always exits 0. The outcome is the one line of VENV/lmcache-setup.txt:
#   "ok lmcache <v> vllm <v> torch <v>"  -> plan 42e may run (its record step also checks `import lmcache`)
#   "unavailable: <why>"                  -> skip 42e; the other arms do not need LMCache
# Env: LMCACHE_SPEC (default "lmcache"; e.g. "lmcache==0.3.9" to try one version). Never touches our own env or its lock.
# Order: run it AFTER the other vLLM arms (42c / 42d / 42f): it adds ~100 packages (a laptop dry run with only vllm + torch
#   pinned resolved lmcache 0.5.8 + cupy-cuda13x + 105 more), none replaced, but new optional imports can change vLLM paths.
set -u
VENV="${1:?usage: lmcache_setup.sh VENV}"
PY="$VENV/bin/python"
OUT="$VENV/lmcache-setup.txt"
SPEC="${LMCACHE_SPEC:-lmcache}"
say() { echo "$*" | tee "$OUT"; }
ver() { "$PY" -c "import importlib.metadata as m; print(m.version('$1'))" 2>/dev/null; }

[ -x "$PY" ] || { echo "unavailable: no python in $VENV (make box ARGS=\"setup --engine vllm\" first)"; exit 0; }
vllm_v="$(ver vllm)"; torch_v="$(ver torch)"
[ -n "$vllm_v" ] && [ -n "$torch_v" ] || { say "unavailable: vllm or torch not installed in $VENV"; exit 0; }
pins="$(mktemp)"
uv pip freeze --python "$PY" >"$pins" 2>/dev/null || { say "unavailable: uv pip freeze failed"; rm -f "$pins"; exit 0; }
echo "pinned $(wc -l <"$pins") installed packages (vllm $vllm_v, torch $torch_v); trying $SPEC"
# show what would change first (the log of `make box` keeps it)
uv pip install --python "$PY" --constraint "$pins" --only-binary :all: --dry-run "$SPEC" 2>&1 | tail -20
if ! uv pip install --python "$PY" --constraint "$pins" --only-binary :all: "$SPEC"; then
  say "unavailable: no binary $SPEC fits vllm $vllm_v + torch $torch_v (resolver refused; nothing installed)"
  rm -f "$pins"; exit 0
fi
rm -f "$pins"
if [ "$(ver vllm)" != "$vllm_v" ] || [ "$(ver torch)" != "$torch_v" ]; then  # cannot happen with the pins; checked
  say "unavailable: vllm or torch changed ($(ver vllm) / $(ver torch)); rebuild the venv: make box ARGS=\"setup --engine vllm\""
  exit 0
fi
# the CUDA extension, if the wheel has one, is where a torch ABI mismatch shows (undefined symbol)
if ! err="$("$PY" -c "import importlib, importlib.util as u, lmcache
if u.find_spec('lmcache.c_ops'): importlib.import_module('lmcache.c_ops')" 2>&1)"; then
  say "unavailable: lmcache installed but does not import: $(echo "$err" | tail -1)"
  exit 0
fi
say "ok lmcache $(ver lmcache) vllm $vllm_v torch $torch_v"
exit 0
