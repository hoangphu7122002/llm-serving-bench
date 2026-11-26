"""System-architecture figures for the report and the slides. Re-draw with (from docs/report/figures/src):
    python sysdiag_overview.py            # four figures, colour and B/W
    python sysdiag_overview.py --audit    # also print the layout audit (text in boxes, crossings, labels)

Outputs: docs/report/figures/system/fig-sys-{overview,api,batch,aws}-{color,bw}.{png,pdf}
Every box and number comes from the repo; where the code and the notes disagree, the figure follows the code:
  endpoint/src/core/ (gateway, admission, ratelimit, routing, scaling, batch), endpoint/src/adapters/,
  endpoint/config/, endpoint/deploy/aws/terraform/, endpoint/deploy/modal/pool.py, configs/slo.yaml,
  docs/notes/30, 31, 33 and docs/report/chapters/08-serving-system.tex.
Only boxes that are not built carry a mark (dotted border, cross hatch, DESIGN ONLY); detail goes in the caption.
"""
from __future__ import annotations

import sys

from sysdiag import Diagram

W, H = 13.33, 7.5


# ---- A. overview: clients | gateway + state | pools, control loop below -----------------------------------------------
def fig_overview(mode: str, audit: bool = False):
    d = Diagram(W, H, mode)
    top, bot = 7.3, 2.85
    d.group("g1", 0.3, bot, 2.45, top - bot, "Clients")
    d.group("g2", 3.35, bot, 4.75, top - bot, "Gateway + shared state")
    d.group("g3", 8.7, bot, 4.35, top - bot, "GPU pools on Modal")

    r1, h1, r2, h2 = 5.3, 1.2, 3.1, 1.1
    d.node("apps", 0.55, r1, 1.95, h1, "client", "Apps\n(OpenAI SDK)")
    d.node("jobs", 0.55, r2, 1.95, h2, "client", "Batch jobs")
    d.node("gw", 3.6, r1, 2.8, h1, "own", "Gateway")
    d.node("bapi", 3.6, r2, 1.3, h2, "own", "Batch\nAPI")
    d.node("slots", 5.45, r2, 2.4, 1.0, "store", "Slots + queue")
    d.node("long", 8.95, r1, 1.9, h1, "gpu", "LLM long")
    d.node("short", 10.95, r1, 1.85, h1, "gpu", "LLM short")
    d.node("emb", 8.95, r2, 1.9, h2 + 0.1, "gpu", "Embedding")
    d.node("vlm", 10.95, r2, 1.85, h2 + 0.1, "gpu", "VLM", sub="measured\nstart on demand: no")
    d.node("prom", 4.6, 1.3, 2.4, 0.85, "tool", "Metrics\n(Prometheus)", fs=12)
    d.node("scal", 9.9, 1.3, 2.0, 0.85, "own", "Scaler")

    ym = r1 + h1 / 2
    # main path (numbered)
    d.arrow([(2.5, ym), (3.6, ym)], "request", "request", (3.05, ym + 0.3), src="apps", dst="gw", step=1,
            sxy=(3.05, ym))
    d.arrow([(6.0, r1), (6.0, 4.1)], "twoway", "take a slot", (6.25, 4.7), ha="left", src="gw", dst="slots",
            step=2, sxy=(6.0, 4.7))
    d.arrow([(6.4, ym), (8.7, ym)], "request", "stream answer", (7.55, ym + 0.3), src="gw", dst="g3", step=3,
            sxy=(7.55, ym))
    # batch entry
    d.arrow([(2.5, 3.65), (3.6, 3.65)], "request", "upload", (3.05, 3.88), src="jobs", dst="bapi")
    d.arrow([(4.25, 4.2), (4.25, r1)], "async", "priority\n= batch", (4.35, 4.75), ha="left", src="bapi",
            dst="gw")
    # control loop
    d.arrow([(5.1, r1), (5.1, 2.15)], "control", "metrics", (5.0, 2.5), ha="right", src="gw", dst="prom")
    d.arrow([(7.0, 1.72), (9.9, 1.72)], "control", "alert", (8.45, 1.92), src="prom", dst="scal")
    d.arrow([(11.2, 2.15), (11.2, 2.85)], "control", "add / drain", (11.3, 2.5), ha="left", src="scal", dst="g3")
    d.arrow([(10.3, 2.15), (10.3, 2.5), (7.5, 2.5), (7.5, 3.1)], "control", "capacity", (7.6, 2.82), ha="left",
            src="scal", dst="slots")

    d.legend(0.4, 0.78, boxes=("own", "gpu", "store", "tool"), design=True)
    d.legend(0.4, 0.32, arrows=("request", "twoway", "async", "control"), steps=True)
    if audit:
        d.audit()
    d.save("fig-sys-overview")


# ---- B. the synchronous API (chat, embeddings) ------------------------------------------------------------------------
def fig_api(mode: str, audit: bool = False):
    d = Diagram(W, H, mode)
    d.node("cli", 0.3, 6.4, 9.65, 0.8, "client", "Client  (OpenAI SDK, department key)")
    d.group("gwg", 0.3, 3.5, 9.8, 2.5, "Gateway", where="bottom")
    ys, hs = 3.85, 1.15
    steps = [("auth", "Auth"), ("lim", "Fair-share\nlimit"), ("rt", "Router\n(long / short)"),
             ("gate", "Wait for slot\n(<= 30 s)"), ("relay", "Relay +\nmeasure")]
    xs = [0.55 + i * 1.95 for i in range(5)]
    for i, ((k, lab), x) in enumerate(zip(steps, xs)):
        d.node(k, x, ys, 1.5, hs, "own", lab, fs=12.5)
        d.step(x + 0.02, ys + hs, i + 1, audit=False)
        if i:
            d.arrow([(xs[i - 1] + 1.5, ys + hs / 2), (x, ys + hs / 2)], "request", src=steps[i - 1][0], dst=k)
    d.node("pool", 11.0, ys, 1.95, hs, "gpu", "Model pool")
    d.arrow([(xs[4] + 1.5, ys + hs / 2), (11.0, ys + hs / 2)], "request", src="relay", dst="pool", step=6,
            sxy=(10.5, ys + hs / 2))
    # client in, answers and refusals out
    top = ys + hs
    d.arrow([(1.45, 6.4), (1.45, top)], "request", "request", (1.35, 5.65), ha="right", src="cli", dst="auth")
    outs = [("auth", "401"), ("lim", "429"), ("rt", "404"), ("gate", "queued / 503"), ("relay", "stream / 502")]
    for (k, lab), x in zip(outs, xs):
        xa = x + 1.25
        d.arrow([(xa, top), (xa, 6.4)], "request", lab, (xa + 0.1, 5.65), ha="left", src=k, dst="cli")
    # shared state and control
    yb, hb = 1.95, 0.9
    d.node("use", 2.3, yb, 1.9, hb, "store", "Usage counts", fs=12.5)
    d.node("slots", 6.15, yb, 2.1, hb, "store", "Slots + queue", fs=12.5)
    d.node("prom", 8.9, yb, 1.75, hb, "tool", "Metrics", fs=12.5)
    d.node("scal", 11.2, yb, 1.75, hb, "own", "Scaler", fs=12.5)
    d.arrow([(3.25, ys), (3.25, yb + hb)], "twoway", "count", (3.35, 3.3), ha="left", src="lim", dst="use")
    d.arrow([(7.15, ys), (7.15, yb + hb)], "twoway", "acquire / release", (7.25, 3.3), ha="left", src="gate",
            dst="slots")
    d.arrow([(9.45, ys), (9.45, yb + hb)], "control", "TTFT, TPOT", (9.55, 3.3), ha="left", src="relay", dst="prom")
    d.arrow([(10.65, yb + hb / 2), (11.2, yb + hb / 2)], "control", "alert", (10.92, yb + hb / 2 + 0.2),
            src="prom", dst="scal")
    d.arrow([(12.1, yb + hb), (12.1, ys)], "control", "replicas", (12.2, 3.3), ha="left", src="scal", dst="pool")
    d.arrow([(11.6, yb), (11.6, 1.62), (7.6, 1.62), (7.6, yb)], "control", "capacity", (9.6, 1.42), src="scal",
            dst="slots")

    d.legend(0.4, 0.92, boxes=("own", "gpu", "store", "tool"))
    d.legend(0.4, 0.4, arrows=("request", "twoway", "control"), steps=True)
    if audit:
        d.audit()
    d.save("fig-sys-api")


# ---- C. the Batch API ----------------------------------------------------------------------------------------------
def fig_batch(mode: str, audit: bool = False):
    d = Diagram(W, H, mode)
    y1, h1 = 4.3, 1.1
    ym = y1 + h1 / 2
    d.node("cli", 0.3, y1, 1.2, h1, "client", "Client")
    d.node("api", 2.4, y1, 1.9, h1, "own", "Batch API")
    d.node("q", 5.2, y1, 1.5, h1, "store", "Task\nqueue")
    d.node("wk", 7.6, y1, 1.4, h1, "own", "Workers")
    d.node("gw", 9.9, y1, 1.3, h1, "own", "Gateway")
    d.node("pool", 11.9, y1, 1.15, h1, "gpu", "GPU\npool")
    d.node("state", 1.4, 6.25, 1.8, 0.9, "store", "Batch state", fs=12.5)
    d.node("files", 3.6, 6.25, 5.4, 0.9, "store", "Files (S3)")
    d.node("redo", 5.2, 2.4, 1.5, 0.95, "own", "Redrive", design=True, fs=12.5)
    d.node("dlq", 7.6, 2.4, 1.4, 0.95, "store", "Dead\nletters", fs=12.5)

    d.arrow([(1.5, ym), (2.4, ym)], "twoway", "upload,\npoll, get", (1.95, ym + 0.48), src="cli", dst="api",
            step=1, sxy=(1.95, ym))
    d.arrow([(4.3, ym), (5.2, ym)], "async", "split", (4.75, ym + 0.32), src="api", dst="q", step=2,
            sxy=(4.5, ym))
    d.arrow([(6.7, ym), (7.6, ym)], "async", "pull", (7.15, ym + 0.32), src="q", dst="wk", step=3, sxy=(6.9, ym))
    d.arrow([(9.0, ym), (9.9, ym)], "request", "priority\n= batch", (9.45, ym + 0.48), src="wk", dst="gw", step=4,
            sxy=(9.45, ym))
    d.arrow([(11.2, ym), (11.9, ym)], "request", src="gw", dst="pool", step=5, sxy=(11.55, ym))
    d.arrow([(2.8, y1 + h1), (2.8, 6.25)], "twoway", "status", (2.9, 5.82), ha="left", src="api", dst="state")
    d.arrow([(3.95, y1 + h1), (3.95, 6.25)], "request", "input", (4.05, 5.82), ha="left", src="api", dst="files")
    d.arrow([(8.6, y1 + h1), (8.6, 6.25)], "request", "results", (8.35, 5.82), ha="right", src="wk", dst="files",
            step=6, sxy=(8.6, 5.82))
    # failure path
    d.arrow([(8.3, y1), (8.3, 3.35)], "async", "after 4 tries", (8.4, 3.85), ha="left", src="wk", dst="dlq")
    d.arrow([(7.6, 2.87), (6.7, 2.87)], "async", "after fix", (7.15, 3.18), src="dlq", dst="redo")
    d.arrow([(5.95, 3.35), (5.95, y1)], "async", "resend", (6.05, 3.85), ha="left", src="redo", dst="q")

    d.legend(0.4, 1.3, boxes=("own", "gpu", "store"), design=True)
    d.legend(0.4, 0.72, arrows=("request", "twoway", "async"), steps=True)
    if audit:
        d.audit()
    d.save("fig-sys-batch")


# ---- E. as deployed on AWS (Terraform in endpoint/deploy/aws/terraform/) ---------------------------------------------
def fig_aws(mode: str, audit: bool = False):
    d = Diagram(W, H, mode)
    d.group("aws", 1.85, 1.55, 9.1, 5.8, "AWS ap-southeast-1  (Terraform; no VPC)", boundary=True)
    d.node("users", 0.25, 1.85, 1.2, 4.85, "client", "Users")
    d.node("modal", 11.45, 3.95, 1.6, 2.65, "gpu", "Modal\nL4 GPU\npools")
    lam = "(Lambda)"
    d.node("gw", 5.0, 5.75, 2.0, 0.95, "own", "Gateway", sub=lam)
    d.node("ddb", 5.0, 3.95, 2.0, 0.95, "store", "DynamoDB", sub="2 tables")
    d.node("scal", 8.0, 3.95, 1.6, 0.95, "own", "Scaler", sub=lam)
    d.node("ev", 8.6, 2.2, 1.8, 0.85, "tool", "EventBridge", fs=12.5)
    d.node("bapi", 4.7, 2.2, 1.7, 0.9, "own", "Batch API", sub=lam, fs=12.5)
    d.node("s3", 7.0, 2.2, 1.2, 0.9, "store", "S3")
    d.node("sqs", 2.3, 2.2, 1.7, 0.9, "store", "SQS", sub="tasks + DLQ")
    d.node("wk", 2.3, 3.95, 1.7, 0.95, "own", "Worker", sub=lam)
    d.node("ec2", 7.6, 6.3, 3.0, 0.75, "gpu", "EC2 GPU pool", design=True, design_tag="NOT DEPLOYED", fs=12.5)

    # online path
    d.arrow([(1.45, 6.45), (5.0, 6.45)], "request", "Function URL", (3.9, 6.65), src="users", dst="gw", step=1,
            sxy=(2.6, 6.45))
    d.arrow([(6.0, 5.75), (6.0, 4.9)], "twoway", "slots", (6.3, 5.32), ha="left", src="gw", dst="ddb", step=2,
            sxy=(6.0, 5.32))
    d.arrow([(7.0, 5.95), (11.45, 5.95)], "request", "HTTPS + token", (9.2, 5.73), src="gw", dst="modal", step=3,
            sxy=(10.6, 5.95))
    # batch path
    d.arrow([(1.45, 2.0), (5.5, 2.0), (5.5, 2.2)], "request", "Function URL", (3.9, 1.8), src="users", dst="bapi")
    d.arrow([(4.7, 2.65), (4.0, 2.65)], "async", "tasks", (4.35, 2.88), src="bapi", dst="sqs")
    d.arrow([(6.4, 2.65), (7.0, 2.65)], "request", "files", (6.7, 2.88), src="bapi", dst="s3")
    d.arrow([(6.0, 3.1), (6.0, 3.95)], "twoway", "status", (6.1, 3.52), ha="left", src="bapi", dst="ddb")
    d.arrow([(3.15, 3.1), (3.15, 3.95)], "async", "trigger", (3.25, 3.52), ha="left", src="sqs", dst="wk")
    d.arrow([(4.0, 4.42), (5.0, 4.42)], "twoway", "counts", (4.5, 4.62), src="wk", dst="ddb")
    d.arrow([(3.8, 4.9), (3.8, 6.05), (5.0, 6.05)], "request", "batch", (3.9, 5.4), ha="left", src="wk", dst="gw")
    # control
    d.arrow([(9.0, 3.05), (9.0, 3.95)], "control", "1/min", (9.1, 3.5), ha="left", src="ev", dst="scal")
    d.arrow([(7.0, 4.42), (8.0, 4.42)], "twoway", "capacity", (7.5, 4.62), src="ddb", dst="scal")
    d.arrow([(9.6, 4.42), (11.45, 4.42)], "control", "replicas", (10.3, 4.62), src="scal", dst="modal")

    d.legend(0.4, 0.98, boxes=("own", "store", "tool", "gpu"), design=True, design_text="not deployed")
    d.legend(0.4, 0.42, arrows=("request", "twoway", "async", "control"), steps=True)
    if audit:
        d.audit()
    d.save("fig-sys-aws")


def main():
    audit = "--audit" in sys.argv
    for mode in ("color", "bw"):
        fig_overview(mode, audit)
        fig_api(mode, audit)
        fig_batch(mode, audit)
        fig_aws(mode, audit)


if __name__ == "__main__":
    main()
