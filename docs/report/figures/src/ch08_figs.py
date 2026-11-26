"""Chapter 8 figures. Re-draw with (from docs/report/figures/src):  python ch08_extract.py && python ch08_figs.py

Inputs : docs/report/figures/data/ch08-*.csv (ch08_extract.py) and the constants in the sketches, each named in a comment.
Outputs: docs/report/figures/fig-ch08-*.png
Sketches draw only components and numbers that exist in src/serve/ (code), configs/serve/, src/ops/serve/ (Terraform) or in the notes cited in the comments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from style import DATA, plt, save

BLUE, ORANGE, GREEN, PINK, YELLOW, SKY, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#666666", "#B2182B"
INK = "#222222"


def box(ax, x, y, w, h, text, fc="#F2F2F2", ec=INK, fs=7.2, bold=False, ls="-", lw=0.9, ha="center", va="center", pad=0.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.6", fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + w / 2 if ha == "center" else x + 1.0
    ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25, color=INK)


def arrow(ax, x1, y1, x2, y2, ls="-", color=INK, lw=0.9, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=lw, color=color, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def canvas(w=6.8, h=4.2, xl=100, yl=62):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl)
    ax.set_ylim(0, yl)
    ax.axis("off")
    ax.grid(False)
    return fig, ax


# ---- 1. architecture as built ----------------------------------------------------------------------------------------
def fig_architecture():
    fig, ax = canvas(6.8, 4.7, 100, 70)
    box(ax, 0.5, 36, 14, 15, "Clients\nOpenAI SDK,\none base URL,\ndepartment\nkey", fc="#FFFFFF", fs=6.4)
    # gateway
    box(ax, 17, 22, 40, 46, "", fc="#E8F1FA", ec=BLUE, lw=1.2)
    ax.text(37, 65.2, "Gateway (stateless, N copies)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)
    steps = ["1 authenticate the key", "2 route by model and length", "3 fair share per department", "4 take a slot, wait up to T", "5 relay SSE, retry once", "6 record TTFT and TPOT"]
    for i, s_ in enumerate(steps):
        box(ax, 18.5, 56.2 - i * 5.6, 37, 4.5, s_, fc="#FFFFFF", fs=6.6, ha="left")
    # admission state
    box(ax, 17, 5, 40, 12, "Admission state\nslots, leases, usage window\nRedis or DynamoDB", fc="#FFF3D6", ec=YELLOW, fs=6.8)
    # pools on Modal
    box(ax, 64, 22, 35.5, 46, "", fc="#EDF7F2", ec=GREEN, lw=1.2)
    ax.text(81.7, 65.2, "Model pools on Modal", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)
    pools = [("llm-short: SGLang, 1 L4 each", "-"), ("llm-long: prompts >= 3,000 tokens", "-"), ("embed: Qwen3-Embedding-0.6B", "-"), ("vlm: Qwen3-VL-4B, on demand", "--")]
    for i, (s_, ls) in enumerate(pools):
        box(ax, 65.3, 55.6 - i * 8.6, 33, 6.4, s_, fc="#FFFFFF", ls=ls, fs=6.4, ha="left")
    ax.text(81.7, 24.6, "8 slots per replica in the checks", ha="center", va="center", fontsize=6.4, color=GREY)
    # scaler
    box(ax, 64, 3, 35.5, 14, "Scaler\nreads in-flight, refusals,\nreplicas ready; sets min_containers,\nwrites capacity", fc="#FDEBDD", ec=ORANGE, fs=6.4)
    # batch column
    box(ax, 0.5, 5, 12, 9, "Batch API\nvalidate,\nsplit", fc="#FFFFFF", fs=6.4)
    box(ax, 0.5, 20, 12, 9, "SQS tasks,\nDLQ, S3\nfiles", fc="#FFFFFF", fs=6.4)
    arrow(ax, 14.5, 43.5, 17, 43.5)
    arrow(ax, 57, 43.5, 64, 43.5)
    ax.text(60.5, 45.2, "HTTPS,\ntoken", fontsize=5.8, ha="center", va="bottom", color=GREY)
    arrow(ax, 33, 22, 33, 17, ls="--", color=ORANGE)
    arrow(ax, 41, 17, 41, 22, ls="--", color=ORANGE)
    arrow(ax, 64, 10, 57, 10, ls="--", color=ORANGE)
    arrow(ax, 81.7, 17, 81.7, 22, ls="--", color=ORANGE)
    arrow(ax, 6.5, 14, 6.5, 20)
    arrow(ax, 12.5, 26, 17, 33.5, rad=-0.1)
    ax.text(0.5, 33.5, "worker, priority\nbatch", fontsize=5.8, ha="left", va="center", color=GREY)
    ax.text(0.5, 0.2, "solid arrow: request or data path;  dashed arrow: control path;  dashed box: on demand", fontsize=6.2, ha="left", color=GREY)
    save(fig, "fig-ch08-architecture.png")


# ---- 2. what Modal adds: in-region streams and the real engine behind the URL ------------------------------------------
def fig_modal_entry():
    s2 = pd.read_csv(DATA / "ch08-s2-inregion.csv")
    s7 = pd.read_csv(DATA / "ch08-s7.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.34})
    x = np.arange(len(s2))
    a.plot(s2.streams, s2.ttft_p50_s, "o-", color=BLUE, label="TTFT p50")
    a.plot(s2.streams, s2.ttft_p95_s, "s--", color=ORANGE, label="TTFT p95")
    offs = [(8, 6), (8, -12), (8, -12), (6, -13)]
    for (_, r), off in zip(s2.iterrows(), offs):
        a.annotate(f"{int(r.containers)}", (r.streams, r.ttft_p50_s), textcoords="offset points", xytext=off, ha="left", fontsize=6.8, color=GREY)
    a.set_xlabel("parallel streams into one URL")
    a.set_ylabel("TTFT (s)")
    a.set_title("(a) Modal queues silently (fake engine;\ngrey: containers Modal started)", fontsize=7.8)
    a.set_ylim(0, 13.5)
    a.legend(loc="upper left", frameon=False)
    # (b) S7: mix 500/150, TTFT p50 direct vs via Modal
    m = s7[s7.in_tokens == 500]
    lv = [8, 24, 48]
    w = 0.26
    paths = [("direct (run B)", "direct, GPU in eu-south", "#BBBBBB"), ("via Modal (run B)", "via Modal, GPU in eu-south", ORANGE), ("via Modal (run A)", "via Modal, GPU in us-east", BLUE)]
    for i, (key, lab, col) in enumerate(paths):
        sub = m[m.path == key].set_index("streams").reindex(lv)
        b.bar(np.arange(3) + (i - 1) * w, sub.ttft_p50_s, w, color=col, ec=INK, lw=0.5, label=lab)
    b.set_xticks(np.arange(3))
    b.set_xticklabels([f"{v}" for v in lv])
    b.set_xlabel("streams (500 prompt, 150 output tokens)")
    b.set_ylabel("TTFT p50 (s)")
    b.set_title("(b) real SGLang behind the URL (1 L4)", fontsize=8.2)
    b.legend(loc="upper left", frameon=False, fontsize=6.6)
    b.set_ylim(0, 1.6)
    save(fig, "fig-ch08-modal-entry.png")


# ---- 4. embedding and VLM on the LLM's GPU -----------------------------------------------------------------------------
def fig_colocation():
    lad = pd.read_csv(DATA / "ch08-coloc-ladder.csv")
    cfg = pd.read_csv(DATA / "ch08-coloc-configs.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.75})
    xs = np.arange(len(lad))
    a.plot(xs, lad.standard, "o-", color=BLUE)
    a.axhline(0.90, color=RED, lw=0.9)
    a.text(0.0, 0.905, "0.90", color=RED, fontsize=6.6, va="bottom")
    a.set_xticks(xs)
    a.set_xticklabels(["0", "0.2", "1", "2", "20"])
    a.set_xlabel("embedding calls per second on the same L4")
    a.set_ylabel("LLM standard attainment")
    a.set_ylim(0.4, 0.95)
    a.axvline(0.4, color=GREY, lw=0.8, ls=":")
    a.text(0.5, 0.62, "trace mix needs\n0.08 calls/s", fontsize=6.8, color=GREY, ha="left")
    a.set_title("(a) embedding rate ladder, 1 seed", fontsize=8.2)
    ys = np.arange(len(cfg))[::-1]
    cols = [GREY, BLUE, ORANGE, ORANGE, SKY]
    b.barh(ys, cfg["mean"], xerr=cfg.sd, color=cols, ec=INK, lw=0.5, error_kw=dict(lw=0.8, capsize=2))
    b.axvline(0.90, color=RED, lw=0.9)
    b.set_yticks(ys)
    b.set_yticklabels([f"{c}\n({'3 seeds' if s == 3 else '1 seed'})" for c, s in zip(cfg.config, cfg.seeds)], fontsize=6.3)
    for y, mu, sd in zip(ys, cfg["mean"], cfg.sd):
        b.text(mu + sd + 0.015, y, f"{mu:.3f}", va="center", fontsize=6.6)
    b.set_xlim(0, 1.12)
    b.set_xlabel("standard attainment, U = 225")
    b.set_title("(b) what shares the GPU", fontsize=8.2)
    save(fig, "fig-ch08-colocation.png")


# ---- 5. a weekday of the scaling simulation ----------------------------------------------------------------------------
def fig_autoscale_day():
    ts = pd.read_csv(DATA / "ch08-autoscale-weekday.csv")
    h = ts.minute / 60
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"wspace": 0.62})
    a.plot(h, ts.users, color=GREY, lw=1.2, label="users")
    a.set_ylabel("users $U$")
    a.set_xlabel("hour of the weekday")
    a.set_xlim(0, 24)
    a.set_xticks([0, 6, 12, 18, 24])
    a2 = a.twinx()
    a2.step(h, ts.ready, where="post", color=BLUE, lw=1.4, label="replicas")
    a2.set_ylabel("replicas (1 L4 each)")
    a2.set_yticks([1, 2, 4])
    a2.set_ylim(0, 4.6)
    a2.grid(False)
    a2.spines["right"].set_visible(True)
    a.set_title("(a) users and replicas", fontsize=8.2)
    l1, n1 = a.get_legend_handles_labels()
    l2, n2 = a2.get_legend_handles_labels()
    a.legend(l1 + l2, n1 + n2, loc="upper left", bbox_to_anchor=(0.0, 0.8), frameon=False, fontsize=6.6)
    b.plot(h, ts.cost_static4, color=GREY, lw=1.2, label="static 4 x L4")
    b.plot(h, ts.cost_autoscale, color=BLUE, lw=1.4, label="autoscale 1/2/4")
    b.plot(h, ts.cost_static1, color=ORANGE, lw=1.0, ls="--", label="static 1 x L4")
    for lab, col, y in (("$77", GREY, ts.cost_static4.iloc[-1]), ("$42", BLUE, ts.cost_autoscale.iloc[-1]), ("$19", ORANGE, ts.cost_static1.iloc[-1])):
        b.text(24.3, y, lab, fontsize=7, va="center", color=col)
    b.set_xlim(0, 24)
    b.set_xticks([0, 6, 12, 18, 24])
    b.set_xlabel("hour of the weekday")
    b.set_ylabel("cost so far (USD)")
    b.set_title("(b) cumulative cost", fontsize=8.2)
    b.legend(loc="upper left", frameon=False, fontsize=6.6)
    save(fig, "fig-ch08-autoscale-day.png")


# ---- 6. cold start and what it costs in the spike ----------------------------------------------------------------------
def fig_coldstart():
    cold = pd.read_csv(DATA / "ch08-coldstart.csv")
    sens = pd.read_csv(DATA / "ch08-autoscale-start-time.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.95})
    colmap = {"no snapshot": GREY, "snapshot created": YELLOW, "snapshot restore": BLUE}
    ys = np.arange(len(cold))[::-1]
    for y, (_, r) in zip(ys, cold.iterrows()):
        if r.hi > r.lo:
            a.barh(y, r.hi - r.lo, left=r.lo, color=colmap[r.kind], ec=INK, lw=0.5, height=0.55)
            a.text(r.hi + 5, y, f"{int(r.lo)} to {int(r.hi)}", va="center", fontsize=6.6)
        else:
            a.plot([r.lo], [y], "o", color=colmap[r.kind], mec=INK, mew=0.6, ms=6.5)
            a.text(r.lo + 8, y, f"{int(r.lo)}", va="center", fontsize=6.6)
    a.set_yticks(ys)
    a.set_yticklabels(cold.label, fontsize=6.1)
    a.set_xlim(0, 480)
    a.set_xlabel("seconds to a healthy replica")
    a.set_title("(a) cold start of one replica (measured)", fontsize=8.2)
    a.grid(axis="y", alpha=0)
    b.plot(sens.start_min, sens.violating_min, "o-", color=BLUE, ms=4)
    b.axvline(4, color=GREY, lw=0.9, ls="--")
    b.text(4.15, 11.8, "4 min:\nno snapshot", fontsize=6.6, color=GREY, va="top")
    b.axvline(1, color=BLUE, lw=0.9, ls=":")
    b.text(1.15, 11.8, "1 min:\nrestore", fontsize=6.6, color=BLUE, va="top")
    b.set_xlabel("replica start time in the simulation (min)")
    b.set_ylabel("minutes with $U$ above the ready edge")
    b.set_xlim(-0.3, 10.5)
    b.set_ylim(0, 12)
    b.set_title("(b) spike, 100 to 1,200 users in 5 min", fontsize=8.2)
    save(fig, "fig-ch08-coldstart.png")


# ---- 7. the Batch API ---------------------------------------------------------------------------------------------------
def fig_batch():
    fig, ax = canvas(6.8, 3.15, 100, 46)
    box(ax, 0.5, 33, 13, 11, "Client\nfile.jsonl", fc="#FFFFFF", fs=7)
    box(ax, 19, 33, 17, 11, "Batch API\nvalidate each line,\nsplit into tasks", fc="#E8F1FA", ec=BLUE, fs=6.5)
    box(ax, 41, 33, 15, 11, "SQS\nbatch-tasks", fc="#FFF3D6", ec=YELLOW, fs=6.8)
    box(ax, 61, 33, 15, 11, "Batch worker\n1 task per call", fc="#E8F1FA", ec=BLUE, fs=6.8)
    box(ax, 81, 33, 18, 11, "Gateway\nX-Priority: batch,\nspare slots only", fc="#EDF7F2", ec=GREEN, fs=6.6)
    box(ax, 41, 20.5, 15, 8, "DLQ", fc="#FBEAEA", ec=RED, fs=6.8)
    box(ax, 19, 8.5, 57, 9.5, "S3 files: input, one result per task, output.jsonl, errors.jsonl\nbatch state: Redis or DynamoDB", fc="#FFFFFF", fs=6.3)
    box(ax, 81, 8.5, 18, 9.5, "Sweeper\nevery 5 min", fc="#FDEBDD", ec=ORANGE, fs=6.6)
    arrow(ax, 13.5, 38.5, 19, 38.5)
    arrow(ax, 36, 38.5, 41, 38.5)
    arrow(ax, 56, 38.5, 61, 38.5)
    arrow(ax, 76, 38.5, 81, 38.5)
    arrow(ax, 48.5, 33, 48.5, 28.5, color=RED)
    ax.text(50, 30.7, "after 4 tries", fontsize=6.0, color=RED, ha="left", va="center")
    arrow(ax, 27.5, 33, 27.5, 18)
    arrow(ax, 68.5, 33, 68.5, 18)
    arrow(ax, 81, 13.2, 76, 13.2, ls="--", color=ORANGE)
    states = ["validating", "in_progress", "finalizing", "completed"]
    ax.text(0.5, 4.8, "status of a batch:", fontsize=6.8, color=GREY, ha="left", va="center")
    for i, s_ in enumerate(states):
        box(ax, 19 + i * 16, 1.8, 13, 6, s_, fc="#F2F2F2", fs=6.6)
        if i < 3:
            arrow(ax, 32 + i * 16, 4.8, 35 + i * 16, 4.8)
    ax.text(84, 4.6, "or failed, cancelled,\nexpired; window 24 h", fontsize=6.0, color=GREY, ha="left", va="center")
    save(fig, "fig-ch08-batch.png")


# ---- 8. where each part runs ---------------------------------------------------------------------------------------------
def fig_deployment():
    fig, ax = canvas(6.8, 4.1, 100, 60)
    # laptop column
    box(ax, 0.5, 6, 41, 50, "", fc="#F7F7F7", ec=GREY, lw=1.0)
    ax.text(21, 53.3, "Laptop stack + Modal pool", ha="center", fontsize=7.8, fontweight="bold")
    ax.text(21, 50, "the nine checks ran here", ha="center", fontsize=6.8, color=GREY)
    for i, s in enumerate(["gateway, scaler, Batch API, worker\n(host processes)", "Redis, LocalStack (SQS, S3),\nPrometheus, Alertmanager (Docker)"]):
        box(ax, 3, 36 - i * 12.5, 36, 9.5, s, fc="#FFFFFF", fs=6.6)
    box(ax, 3, 9, 36, 10.5, "Modal pool llm-short\nSGLang, 1 L4 per replica, 0 to 4", fc="#EDF7F2", ec=GREEN, fs=6.8)
    arrow(ax, 21, 23.5, 21, 19.5)
    # aws column
    box(ax, 58.5, 6, 41, 50, "", fc="#F7F7F7", ec=GREY, lw=1.0)
    ax.text(79, 53.3, "AWS ap-southeast-1 (Terraform)", ha="center", fontsize=7.8, fontweight="bold")
    ax.text(79, 50, "applied; real pool checked (note 42)", ha="center", fontsize=6.8, color=GREY)
    box(ax, 61, 36, 36, 9.5, "5 Lambdas: gateway, batch-api,\nworker, sweeper, scaler", fc="#FFFFFF", fs=6.4)
    box(ax, 61, 23.5, 36, 9.5, "DynamoDB (slots, usage, batches)\nSQS + DLQ, S3, SSM, SNS alarm", fc="#FFFFFF", fs=6.4)
    box(ax, 61, 9, 36, 10.5, "Modal pool (same code)\nvia HTTPS and proxy token", fc="#EDF7F2", ec=GREEN, fs=6.8)
    arrow(ax, 79, 36, 79, 33)
    arrow(ax, 79, 23.5, 79, 19.5)
    # middle banner
    box(ax, 43, 24, 14, 22, "all 5 Lambdas\nshared 10\nconcurrent\nexecutions;\nquota now\n1,000", fc="#FBEAEA", ec=RED, fs=6.2)
    arrow(ax, 57, 40, 61, 40, color=RED)
    ax.text(50, 2.2, "same core and adapters; a pool is one URL, the platform is only the scaler (ADR-0003)", fontsize=6.6, ha="center", color=GREY)
    save(fig, "fig-ch08-deployment.png")


# ---- 9. Lambda executions a chat load needs ------------------------------------------------------------------------------
def fig_lambda():
    U = np.arange(0, 1301)
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    lo, hi = 1.7 / 225 * U, 2.2 / 225 * U  # in flight measured at U = 225 (note 32 section 3), scaled linearly with U
    ax.fill_between(U, lo, hi, color=SKY, alpha=0.55, label="measured at 225 users, scaled with $U$ (1.7 to 2.2 per 225)")
    R, Z = 2.45, 351.5
    ax.plot(U, U * R / (R + Z), color=BLUE, lw=1.4, label="Eq. 1 with $R$ = 2.45 s, $Z$ = 351.5 s (lower bound)")
    ax.axhline(10, color=RED, lw=1.1)
    ax.text(5, 9.7, "former account limit: 10 concurrent executions (raised to 1,000, note 42)", color=RED, fontsize=7, va="top")
    for u, lab in ((225, "1 L4\n225"), (640, "2 L4\n640"), (1200, "4 L4\n1,200")):
        ax.axvline(u, color=GREY, lw=0.7, ls=":")
        ax.text(u + 8, 0.35, lab, fontsize=6.6, color=GREY, va="bottom")
    ax.set_xlim(0, 1300)
    ax.set_ylim(0, 14)
    ax.set_xlabel("users $U$")
    ax.set_ylabel("chat streams in flight\n(one Lambda execution each)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.6)
    save(fig, "fig-ch08-lambda.png")


# ---- 9. flow diagrams (request, scaler loop, cold start, failures, benchmark) ------------------------------------------
def _seq(ax, x1, x2, y, text, ls="-", color=INK, above=True, fs=6.3, ha="center"):
    arrow(ax, x1, y, x2, y, ls=ls, color=color)
    tx = (x1 + x2) / 2 if ha == "center" else min(x1, x2) + 1
    ax.text(tx, y + 0.9, text, fontsize=fs, ha=ha, va="bottom", color=color, bbox=dict(fc="white", ec="none", pad=0.6))


def fig_flow_request():
    fig, ax = canvas(6.8, 4.7, 100, 78)
    xs = {"c": 9, "g": 38, "a": 66, "p": 91}
    names = {"c": "Client", "g": "Gateway", "a": "Admission\nstate", "p": "Pool replica\n(SGLang, 1 L4)"}
    for k, x in xs.items():
        box(ax, x - 8.5, 72, 17, 5.5, names[k], fc="#E8F1FA" if k == "g" else "#FFFFFF", ec=BLUE if k == "g" else INK, fs=6.6, bold=True)
        ax.plot([x, x], [2, 72], color="#999999", lw=0.7, ls=(0, (4, 3)), zorder=0)
    c, g, a, p = xs["c"], xs["g"], xs["a"], xs["p"]
    y = 68
    _seq(ax, c, g, y, "POST /v1/chat/completions + key"); y -= 5.8
    for lab, rej in (("1 authenticate the key", "401"), ("2 route: model, length", "404 unknown model"), ("3 fair share (usage, 60 s)", "429 + Retry-After")):
        box(ax, g + 2.5, y - 2.3, 24, 4.6, lab, fc="#FFFFFF", fs=6.0)
        arrow(ax, g, y, c, y, ls="--", color=RED)
        ax.text((g + c) / 2, y + 0.9, rej, fontsize=6.3, color=RED, va="bottom", ha="center")
        y -= 6.0
    y -= 0.4
    _seq(ax, g, a, y, "4 take a slot (priority, arrival)"); y -= 5.0
    box(ax, a - 12, y - 2.4, 24, 5.0, "slot free: granted\nelse queue, wait <= T", fc="#FFF3D6", ec=YELLOW, fs=6.0); y -= 6.6
    _seq(ax, a, g, y, "granted"); y -= 5.0
    arrow(ax, g, y, c, y, ls="--", color=RED); ax.text((g + c) / 2, y + 0.9, "503 + Retry-After (no slot after T)", fontsize=6.0, color=RED, va="bottom", ha="center")
    ax.text(g + 1.5, y - 1.2, "T = 30 s; 90 s while the pool has no replica", fontsize=5.9, color=GREY, va="top", bbox=dict(fc="white", ec="none", pad=0.6)); y -= 7.2
    _seq(ax, g, p, y, "5 stream request"); y -= 5.0
    _seq(ax, p, g, y, "SSE chunks (tokens)"); y -= 4.4
    ax.text(p - 1, y - 2.0, "no answer before 1st byte: retry once, else 502 to client", fontsize=5.9, color=RED, ha="right", va="center", bbox=dict(fc="white", ec="none", pad=0.6)); y -= 5.0
    _seq(ax, g, c, y, "relay tokens; record TTFT, TPOT", fs=6.0); y -= 5.0
    _seq(ax, g, a, y, "6 release the slot; lease renewed every 30 s while streaming", fs=5.9, ha="left"); y -= 4.6
    ax.text(0.5, 0.2, "red dashed: refusal or failure path", fontsize=6.0, color=GREY)
    save(fig, "fig-ch08-flow-request.png")


def fig_flow_scaler():
    fig, ax = canvas(6.8, 3.6, 100, 56)
    # row 1: metrics -> rules -> decision -> platform
    box(ax, 0.5, 36, 21, 17, "1 Metrics, per pool\nin-flight vs capacity\nage of oldest ticket\nrefusals\nready replicas", fc="#FFFFFF", fs=6.2)
    box(ax, 26, 36, 22, 17, "2 Alert rules\nup: in-flight >= 70% of slots\nfor 1 min, or oldest ticket\n>= 5 s, or any refusal\ndown: queue empty and\nin-flight < 10% for 10 min", fc="#FDEBDD", ec=ORANGE, fs=5.6)
    box(ax, 53, 36, 21, 17, "3 Decision\n+1 or -1 replica\nkeep min..max (max 4)\nwarm schedule = floor\nno step inside the\ncooldown of the last one", fc="#FFF3D6", ec=YELLOW, fs=5.9)
    box(ax, 79, 36, 20.5, 17, "4 Platform call\nset min_containers\n(idempotent: same\ncount once);\ndown: slots go first", fc="#EDF7F2", ec=GREEN, fs=6.0)
    for x1, x2 in ((21.5, 26), (48, 53), (74, 79)):
        arrow(ax, x1, 44.5, x2, 44.5)
    # row 2: start -> health -> capacity -> traffic
    box(ax, 79, 9, 20.5, 17, "5 Replica starts\nno snapshot: 235 s first\ndeploy, about 257 s later\nsnapshot restore:\n14 to 26 s", fc="#FFFFFF", fs=5.8)
    box(ax, 53, 9, 21, 17, "6 Health\nready = container that\nanswers (Modal's\nregistered containers);\nnot yet ready: no slots", fc="#FFFFFF", fs=5.9)
    box(ax, 26, 9, 22, 17, "7 Capacity\nready replicas x slots\nwritten to admission\nstate (8 slots in\nthe checks)", fc="#E8F1FA", ec=BLUE, fs=6.0)
    box(ax, 0.5, 9, 21, 17, "8 Traffic\ngateway grants slots,\nqueued requests start;\nin-flight rises or falls", fc="#FFFFFF", fs=6.0)
    arrow(ax, 89, 36, 89, 26)
    for x1, x2 in ((79, 74), (53, 48), (26, 21.5)):
        arrow(ax, x1, 17.5, x2, 17.5)
    arrow(ax, 11, 26, 11, 36, ls="--", color=GREY)
    ax.text(12, 31, "closes the loop", fontsize=5.9, color=GREY, va="center")
    ax.text(0.5, 2.8, "scaler runs: Alertmanager webhook on the laptop, scheduled function once a minute on AWS (same rules). reconcile() also re-asserts\nthe target when ready < target. A pool at 0 shows no load, so a refusal alone is an overload signal.", fontsize=5.9, color=GREY, va="center")
    save(fig, "fig-ch08-flow-scaler.png")


def fig_flow_coldstart():
    fig = plt.figure(figsize=(6.8, 3.3))
    ax = fig.add_axes([0, 0.30, 1, 0.70]); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    lanes = [
        ("A  No snapshot", ["pull image,\nstart container", "setup before\nthe engine", "load weights", "capture\nCUDA graphs", "ready;\nfirst chat"], GREY, "235 s first deploy,\n257 s on a later day"),
        ("B  First start,\nsnapshot on", ["same steps\nas A", "warm up:\n3 chats", "release GPU\nmemory", "Modal takes\nthe snapshot", "ready"], YELLOW, "291 s (also\nmakes the snapshot)"),
        ("C  Restore", ["restore\ncontainer", "/resume_memory_\noccupation", "ready;\nfirst chat"], BLUE, "26 s and 14 s\n(two restores)"),
    ]
    for i, (lab, steps, col, tot) in enumerate(lanes):
        y = 28 - i * 13.5
        ax.text(0.5, y + 4.2, lab, fontsize=6.8, fontweight="bold", va="center", color=INK)
        n = len(steps); w = 11.6; gap = 1.4; x0 = 17
        for j, st in enumerate(steps):
            box(ax, x0 + j * (w + gap), y, w, 8.4, st, fc="#FFFFFF" if j < n - 1 else "#EDF7F2", ec=col, lw=1.1, fs=5.5)
            if j: arrow(ax, x0 + j * (w + gap) - gap, y + 4.2, x0 + j * (w + gap), y + 4.2)
        ax.text(82.5, y + 4.2, tot, fontsize=6.1, ha="left", va="center", color=INK)
    ax2 = fig.add_axes([0.18, 0.06, 0.58, 0.17])
    vals = [(257, GREY, "A  about 257 s"), (291, YELLOW, "B  291 s"), (26, BLUE, "C  14 to 26 s (bar: 26)")]
    for k, (v, col, lab) in enumerate(vals):
        ax2.barh(2 - k, v, color=col, ec=INK, lw=0.5, height=0.7)
        ax2.text(v + 5, 2 - k, lab, va="center", fontsize=6.3)
    ax2.set_xlim(0, 420); ax2.set_ylim(-0.6, 2.6); ax2.set_yticks([]); ax2.grid(False)
    ax2.set_xlabel("seconds to a replica that answers (to scale; A: later-day value, C: slower restore)", fontsize=6.3)
    ax2.tick_params(labelsize=6.3)
    ax2.spines["left"].set_visible(False)
    save(fig, "fig-ch08-flow-coldstart.png")


def fig_flow_failure():
    fig, ax = canvas(6.8, 3.5, 100, 54)
    ax.text(0.5, 52, "Online request, after the slot is granted", fontsize=7.2, fontweight="bold", va="center")
    box(ax, 0.5, 38, 15, 9, "pool call\nstarts", fc="#FFFFFF", fs=6.3)
    box(ax, 20, 38, 24, 9, "a byte arrived\nbefore it failed?", fc="#FFF3D6", ec=YELLOW, fs=6.3)
    box(ax, 49, 38, 24, 9, "no status, 429, 503\nor other 5xx?", fc="#FFF3D6", ec=YELLOW, fs=6.3)
    box(ax, 78, 38, 21.5, 9, "retry once; the\nclient sees nothing", fc="#EDF7F2", ec=GREEN, fs=6.0)
    arrow(ax, 15.5, 42.5, 20, 42.5); arrow(ax, 44, 42.5, 49, 42.5); arrow(ax, 73, 42.5, 78, 42.5)
    ax.text(46.5, 43.6, "no", fontsize=6, color=GREY, ha="center", va="bottom")
    ax.text(75.5, 43.6, "yes", fontsize=6, color=GREY, ha="center", va="bottom")
    box(ax, 20, 24, 24, 9, "yes: SSE error event;\nthe client regenerates", fc="#FFFFFF", ec=RED, fs=6.0)
    box(ax, 49, 24, 24, 9, "other status (400, 401):\nno retry, 502", fc="#FFFFFF", ec=RED, fs=6.0)
    box(ax, 78, 24, 21.5, 9, "retry fails too:\n502 + Retry-After", fc="#FFFFFF", ec=RED, fs=6.0)
    arrow(ax, 32, 38, 32, 33, color=RED); arrow(ax, 61, 38, 61, 33, color=RED); arrow(ax, 88.7, 38, 88.7, 33, color=RED)
    ax.text(62, 35.5, "no", fontsize=6, color=GREY, va="center")
    ax.text(33, 35.5, "yes", fontsize=6, color=GREY, va="center")
    ax.text(99.5, 52, "Refused before any pool call: 429 (department over share)\nor 503 (no slot within T), both with Retry-After", fontsize=5.9, color=RED, va="center", ha="right")
    ax.text(0.5, 20.5, "Batch task (worker, an ordinary client at the lowest priority)", fontsize=7.2, fontweight="bold", va="center")
    box(ax, 0.5, 8, 15, 8, "task fails", fc="#FFFFFF", fs=6.3)
    box(ax, 21, 8, 24, 8, "status 408, 429, 5xx\nor none?", fc="#FFF3D6", ec=YELLOW, fs=6.0)
    box(ax, 51, 8, 24, 8, "attempts < 4?", fc="#FFF3D6", ec=YELLOW, fs=6.2)
    box(ax, 79.5, 8, 20, 8, "send again, random\ndelay up to 2, 4, ...\n60 s", fc="#EDF7F2", ec=GREEN, fs=5.4)
    arrow(ax, 15.5, 12, 21, 12); arrow(ax, 45, 12, 51, 12); arrow(ax, 75, 12, 79.5, 12)
    ax.text(48, 13, "yes", fontsize=6, color=GREY, ha="center", va="bottom"); ax.text(77.2, 13, "yes", fontsize=6, color=GREY, ha="center", va="bottom")
    box(ax, 21, 0.5, 24, 4.6, "no: errors.jsonl", fc="#FFFFFF", ec=RED, fs=6.0)
    box(ax, 51, 0.5, 24, 4.6, "no: dead-letter queue", fc="#FFFFFF", ec=RED, fs=6.0)
    arrow(ax, 33, 8, 33, 5.1, color=RED); arrow(ax, 63, 8, 63, 5.1, color=RED)
    save(fig, "fig-ch08-flow-failure.png")


def fig_flow_bench():
    fig, ax = canvas(6.8, 3.7, 100, 58)
    box(ax, 0.5, 40, 22, 16, "Load generator\nU closed-loop users:\nsend, read to the end,\nthink Z, repeat;\nseeded, warm-up\nnot counted", fc="#FFFFFF", fs=5.8)
    box(ax, 27, 40, 17, 16, "Gateway\nauth, queue,\nroute, relay", fc="#E8F1FA", ec=BLUE, fs=6.2)
    box(ax, 49, 40, 17, 16, "Pool\nreplicas on L4\n(or the engine\nalone)", fc="#EDF7F2", ec=GREEN, fs=6.2)
    box(ax, 71, 40, 28.5, 16, "Per-request log\nTTFT, TPOT, status;\na failure or time-out counts\nas a miss", fc="#FFF3D6", ec=YELLOW, fs=6.0)
    for x1, x2 in ((22.5, 27), (44, 49)):
        arrow(ax, x1, 48, x2, 48)
    arrow(ax, 66, 48, 71, 48)
    arrow(ax, 49, 43, 44, 43, color=GREY); arrow(ax, 27, 43, 22.5, 43, color=GREY)
    box(ax, 71, 20, 28.5, 14, "SLO check per tier\nstandard: TTFT 1 s,\nTPOT 50 ms\nattainment = share of all\ncounted requests that meet it", fc="#FDEBDD", ec=ORANGE, fs=5.8)
    box(ax, 38, 20, 28, 14, "Pass rule\n>= 0.90 (one seed: mean)\nthree seeds: mean minus\nsd >= 0.90", fc="#FFF3D6", ec=YELLOW, fs=6.0)
    box(ax, 0.5, 20, 33, 14, "Edge users\nlargest U that passes;\nraise U until it fails", fc="#FFFFFF", fs=6.2)
    arrow(ax, 85, 40, 85, 34); arrow(ax, 71, 27, 66, 27); arrow(ax, 38, 27, 33.5, 27)
    box(ax, 0.5, 1, 45, 11, "Users per GPU = edge / GPUs", fc="#EDF7F2", ec=GREEN, fs=6.4)
    box(ax, 53, 1, 46.5, 11, "Users per USD per hour = edge / (GPUs x price)\nprice 0.80 USD per L4-hour (assumed)", fc="#EDF7F2", ec=GREEN, fs=6.0)
    arrow(ax, 17, 20, 17, 12); arrow(ax, 76, 12.5, 76, 12.5)
    arrow(ax, 30, 20, 70, 12, rad=0.0)
    arrow(ax, 12, 38, 12, 34.5, color=GREY, ls="--")
    ax.text(13, 37, "next U", fontsize=5.8, color=GREY, va="center")
    save(fig, "fig-ch08-flow-bench.png")


if __name__ == "__main__":
    fig_architecture()
    fig_modal_entry()
    fig_colocation()
    fig_autoscale_day()
    fig_coldstart()
    fig_batch()
    fig_deployment()
    fig_lambda()
    fig_flow_request()
    fig_flow_scaler()
    fig_flow_coldstart()
    fig_flow_failure()
    fig_flow_bench()
