"""The serving endpoint (src/serve) in the AWS-architecture style of the ott-chat figures, colour and bw.

    uv run python docs/serve/figures/src/make_aws_figs.py            # every figure, both variants
    uv run python docs/serve/figures/src/make_aws_figs.py chat batch # only these
    make serve-figs                                                  # the same as the first line

Writes docs/serve/figures/serve-<name>-color.png and serve-<name>-bw.png. Needs Google Chrome (CHROME=...
for another binary) and Pillow (root uv env). No network, no cloud call.

Every box and arrow is read from the code and config (checked 2026-11-26, branch docs/serve-aws-figs):
  AWS     src/ops/serve/aws/terraform/{lambda,storage,alarms,iam,data,variables}.tf, configs/*.tftpl,
          README.md; applied once (CHANGELOG Step 142, 55 llmep-* resources), real-pool runs in note 42.
  Modal   src/ops/serve/modal/pool.py (SGLang, Qwen3-4B-Instruct-2507, 1x L4 per replica, max_containers 4,
          8 slots, requires_proxy_auth, target_concurrency 0, Volume bench-models); only llm-short deployed.
  Stack   docker/compose.serve.yml, configs/serve/{compose,modal,prometheus}/*, scripts/serve/modal_stack.py.
  Code    core/gateway/service.py (401, 404, 429, queue T then 503, relay, release, telemetry),
          core/batch/{service,worker,sweeper,finalizer,retry,lifecycle}.py, core/scaling/service.py,
          adapters/*.py, apps/*/entrypoint.py, apps/serverless/*.py.
Not built (dashed, tagged "not built"): EC2 GPU pool (AwsScaler code, no Terraform), the llm-long / embed /
vlm pools on Modal (routes in the example config only), DLQ redrive (no script).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aws_kit as k  # noqa: E402
from aws_kit import AZBLUE, GREY, INK, ORANGE, SLATE, SUB, TARGET, TEAL, Fig, W  # noqa: E402

OUT = Path(__file__).resolve().parents[1]


def _nb_key(c: Fig, x: float, y: float) -> None:
    c.rect(x, y - 15, x + 50, y + 3, stroke=TARGET, dash="8,5", fill="#fff8f4", sw=2, rx=4)


NOT_BUILT = ("not built: code or config only", _nb_key)


def modal_pool(c: Fig, id: str, x0: float, y0: float, x1: float, y1: float, chips: int = 2, sub=True) -> None:
    """The deployed Modal pool: one app, replicas of SGLang on 1x L4 each."""
    c.rect(x0, y0, x1, y1, stroke="#16181d", fill="#f6fdf3", sw=2, rx=8)
    cx = (x0 + x1) / 2
    c.text(cx, y0 + 26, "App llmep-llm-short", 18, "bold", "middle", INK)
    c.text(cx, y0 + 46, "Modal Server “serve”, one URL", 15.5, "normal", "middle", SUB)
    step = (x1 - x0) / (chips + 1)
    for i in range(chips):
        x = x0 + step * (i + 1)
        c.icon(x, y0 + 100, "gpu", 54, "L4")
        c.text(x, y0 + 146, f"replica {i + 1}", 16, "bold", "middle", INK)
        c.text(x, y0 + 165, "SGLang", 15, "normal", "middle", SUB)
        c.text(x, y0 + 183, "Qwen3-4B", 15, "normal", "middle", SUB)
    if sub:
        c.text(cx, y0 + 214, "0 to 4 replicas, 1x L4 each", 15.5, "bold", "middle", INK)
        c.text(cx, y0 + 234, "8 slots per replica,", 15, "normal", "middle", SUB)
        c.text(cx, y0 + 252, "proxy auth required", 15, "normal", "middle", SUB)
    c.nodes[id] = dict(x=cx, y=(y0 + y1) / 2, w=(x1 - x0) / 2, h=(y1 - y0) / 2, top=y0, bottom=y1)


# ====================================================================================================
def fig_aws() -> Fig:
    """Overall: the serverless endpoint on AWS as applied by Terraform, GPUs on Modal."""
    c = Fig(1130)
    bot = c.legend(
        [
            "An app calls the gateway's Function URL with a department key",
            "The gateway takes a slot in DynamoDB; none free: 503 at once",
            "It calls the Modal pool with the proxy token, streams the answer",
            "EventBridge starts the scaler every minute; it looks for 45 s",
            "The scaler sets Modal min_containers and writes the capacity",
            "A batch job uploads a .jsonl file and creates a batch: tasks to SQS",
            "SQS starts the worker per task; it calls the gateway (batch priority)",
            "Sweeper every 5 min; a dead-lettered task alarms and e-mails",
        ],
        ("req", "async", "ctrl", "fail"),
        extra=(NOT_BUILT,),
    )
    c.group(10, 10, 200, bot, "Clients", stroke=GREY, dash="6,4")
    c.aws(224, 10, 1322, bot, "Region ap-southeast-1 (Singapore) · Terraform, 55 llmep-* resources, no VPC")
    c.group(1346, 10, 1710, bot, "Modal (rented GPUs)", stroke="#16181d", dash="6,4", icon="modal")

    r1, r2, r3, r4, r5 = 140, 320, 500, 660, 820
    c.n("apps", 105, r1, "client", "Apps", ["OpenAI SDK"], size=56)
    c.n("gw", 560, r1, "lambda", "llmep-gateway", ["streaming, 900 s", "no queue (T = 0)"])
    c.n("worker", 330, r2, "lambda", "llmep-worker", ["1 task per call,", "2 at once"])
    c.n("adm", 560, r2, "dynamodb", "llmep-admission", ["slots, usage,", "scaler memory"])
    c.n("scaler", 1040, r2, "lambda", "llmep-scaler", ["Modal SDK,", "55 s timeout"])
    c.n("ssm", 880, 214, "ssm", "Parameter Store", ["Modal token, by hand"], size=48, ts=17, ss=15)
    c.n("sqs", 560, r3, "sqs", "llmep-batch-tasks", ["DLQ after 5 receives"], dlq=True)
    c.n("eb", 1040, r3, "eventbridge", "EventBridge", ["scaler 1/min,", "sweeper 5 min"])
    c.n("cw", 560, r4, "cloudwatch", "CloudWatch alarm", ["DLQ not empty"], size=52)
    c.n("sns", 330, r4, "sns", "SNS llmep-alerts", ["e-mail"], size=52)
    c.n("op", 105, r4, "users", "Operator", ["alarm, budget", "llmep-zero 1 USD"], size=52)
    c.n("batch", 105, r5, "client", "Batch jobs", [".jsonl file"], size=56)
    c.n("bapi", 690, r5, "lambda", "llmep-batch-api", ["/v1/files,", "/v1/batches"])

    # batch state: one box with the table and the bucket
    c.rect(790, 748, 1130, 905, stroke=AZBLUE, dash="6,4", fill="#f5f9fc", sw=1.8, rx=8)
    c.text(802, 768, "batch state", 15.5, "bold", "start", AZBLUE)
    c.icon(880, 805, "dynamodb", 48)
    c.text(880, 851, "llmep-batches", 16.5, "bold", "middle", INK, halo=True)
    c.text(880, 869, "status, counts", 15, "normal", "middle", SUB, halo=True)
    c.icon(1040, 805, "s3", 48)
    c.text(1040, 851, "S3 llmep-batches-", 16.5, "bold", "middle", INK, halo=True)
    c.text(1040, 869, "<account>, 14 days", 15, "normal", "middle", SUB, halo=True)
    c.nodes["state"] = dict(x=960, y=r5, w=170, h=78, top=748, bottom=905)
    c.n("sweeper", 1235, r5, "lambda", "llmep-sweeper", ["expire, finalize"], size=56)
    c.not_built(
        770,
        612,
        1190,
        722,
        "EC2 GPU pool (Auto Scaling Group)",
        ["g6 / L4: the AwsScaler adapter exists,", "Terraform creates no GPU"],
    )

    modal_pool(c, "pool", 1366, 62, 1690, 400)
    c.n(
        "vol",
        1528,
        500,
        "modal",
        "Volume bench-models",
        ["model weights,", "read at cold start"],
        size=48,
        ts=17,
        ss=15,
    )
    c.not_built(
        1366, 640, 1690, 760, "llm-long · embed · vlm", ["routes in the example config,", "no app deployed"]
    )

    # online path
    c.a("apps", "gw", "req", "HTTPS · Function URL", badge=1, lpos=(362, r1 - 10), bpos=(362, r1 - 40))
    c.a("gw", "adm", "req", "take / give back", badge=2, both=True)
    c.path(
        [(c.edge("gw", "r")[0], r1), (1366, r1)],
        "req",
        "HTTPS + proxy token; SSE chunks back",
        badge=3,
        lpos=(960, r1 - 10),
        bpos=(960, r1 - 40),
    )
    # scaling
    c.a("eb", "scaler", "ctrl", "every minute", badge=4)
    c.a("scaler", "adm", "ctrl", "capacity, refusals", both=True)
    c.path(
        [(c.edge("scaler", "r")[0], r2), (1366, r2)],
        "ctrl",
        "min_containers; ready",
        badge=5,
        both=True,
        lpos=(1205, r2 - 10),
        bpos=(1205, r2 - 40),
    )
    c.path([(1528, c.nodes["vol"]["top"]), (1528, 400)], "req", "weights", lpos=(1540, 450, "start"))
    # batch path
    c.a("batch", "bapi", "req", "HTTPS · Function URL", badge=6, lpos=(400, r5 - 10), bpos=(400, r5 - 40))
    c.path(
        [(690, c.nodes["bapi"]["top"]), (690, r3), (c.edge("sqs", "r")[0], r3)],
        "async",
        "tasks",
        lpos=(700, 585, "start"),
    )
    c.a("bapi", "state", "req")
    c.a(
        "sqs",
        "worker",
        "async",
        "trigger",
        via=[(330, r3)],
        badge=7,
        lpos=(440, r3 - 10),
        bpos=(440, r3 - 40),
    )
    c.path(
        [(330, c.nodes["worker"]["top"]), (330, 165), (c.edge("gw", "l")[0], 165)],
        "req",
        "X-Priority: batch",
        lpos=(340, 245, "start"),
    )
    c.a("eb", "sweeper", "ctrl", via=[(1235, r3)])
    c.a("sweeper", "state", "req", both=True)
    c.step(1235 + 36, r5 - 32, 8)
    # failures
    c.a("sqs", "cw", "fail", "dead letter")
    c.a("cw", "sns", "fail")
    c.a("sns", "op", "fail")
    return c


# ====================================================================================================
def fig_stack() -> Fig:
    """The endpoint as containers: Redis, LocalStack, Prometheus, Alertmanager; pool fake or on Modal."""
    c = Fig(1000)
    bot = c.legend(
        [
            "An app calls a gateway copy; every copy shares one Redis",
            "Slot or wait in Redis (Lua): chat before batch, T = 30 s, then 503",
            "The gateway streams from the pool: fake-engine or Modal",
            "Prometheus scrapes /metrics every 5 s and evaluates the rules",
            "A rule that holds (demo for: 15 s / 90 s) goes to Alertmanager",
            "Alertmanager posts it to the scaler; it sets the replicas",
            "Batch API: files to S3, tasks to SQS (LocalStack), status in Redis",
            "The worker pulls a task and calls the gateway at batch priority",
        ],
        ("req", "async", "ctrl"),
        note="serve-stack runs the apps in containers with platform memory (no real replica); "
        "serve-modal-up runs them on the host, with the scaler on platform modal.",
    )
    c.group(10, 10, 200, bot, "Clients", stroke=GREY, dash="6,4")
    c.group(
        224,
        10,
        1322,
        bot,
        "Laptop · Docker Compose (make serve-stack, make serve-modal-up)",
        stroke=AZBLUE,
        icon="docker",
    )
    c.group(1346, 10, 1710, bot, "Modal (serve-modal-up only)", stroke="#16181d", dash="6,4", icon="modal")

    r1, r2, r3, r4 = 160, 350, 540, 740
    c.n("apps", 105, r1, "client", "Apps", ["OpenAI SDK"], size=56)
    c.n("gw", 560, r1, "app", "gateway :8080", ["N copies, stateless", "FastAPI, SSE"])
    c.n("prom", 840, r1, "prometheus", "Prometheus", ["rules: PoolOverload,", "PoolIdle"], size=56)
    c.n("am", 1090, r1, "alertmanager", "Alertmanager", ["webhook"], size=56)
    c.n("fake", 1240, 205, "app", "fake-engine", ["no GPU, set", "TTFT / TPOT"], size=52, ts=17, ss=15)
    c.n("worker", 330, r2, "app", "batch-worker", ["N coroutines,", "polls SQS"])
    c.n("redis", 560, r2, "redis", "Redis", ["slots + queue (Lua),", "usage, batch status"])
    c.n("scaler", 1000, r2, "app", "scaler :8090", ["/alerts, reconcile"])
    c.rect(250, 480, 900, 640, stroke=SUB, dash="6,4", fill="#f7f9fa", sw=1.6, rx=8)
    c.text(420, 500, "LocalStack (SQS, S3)", 15.5, "bold", "start", SUB)
    c.n("sqs", 330, r3 + 10, "sqs", "batch-tasks", ["+ batch-tasks-dlq"], size=52, ts=17, ss=15, dlq=True)
    c.n("s3", 820, r3 + 10, "s3", "llm-batches", ["files"], size=52, ts=17, ss=15)
    c.n("batch", 105, r4, "client", "Batch jobs", [".jsonl file"], size=56)
    c.n("bapi", 560, r4, "app", "batch-api :8081", ["/v1/files, /v1/batches"])

    modal_pool(c, "pool", 1366, 62, 1690, 420)

    c.a("apps", "gw", "req", "Bearer key", badge=1, lpos=(362, r1 - 10), bpos=(362, r1 - 40))
    c.a("gw", "redis", "req", "slot or wait", badge=2, both=True)
    c.path(
        [(560, c.nodes["gw"]["top"]), (560, 74), (1366, 74)],
        "req",
        "serve-modal-up: HTTPS + proxy token",
        badge=3,
        lpos=(1000, 66),
        bpos=(760, 66),
    )
    c.path([(1240, 74), (1240, c.nodes["fake"]["top"])], "req", "serve-stack", lpos=(1230, 128, "end"))
    c.path(
        [(c.edge("prom", "l")[0], r1), (c.edge("gw", "r")[0], r1)],
        "ctrl",
        "/metrics, 5 s",
        badge=4,
        lpos=(700, r1 - 10),
        bpos=(700, r1 - 40),
    )
    c.a("prom", "am", "ctrl", "alert", badge=5, lpos=(965, r1 - 10), bpos=(965, r1 - 40))
    c.path(
        [(1090, c.nodes["am"]["bottom"]), (1090, 300), (1000, 300), (1000, c.nodes["scaler"]["top"])],
        "ctrl",
        "POST /alerts",
        badge=6,
        lpos=(1080, 268, "end"),
        bpos=(1080, 300),
    )
    c.a("scaler", "redis", "ctrl", "capacity = ready x slots", both=True)
    c.path(
        [(c.edge("scaler", "r")[0], r2 + 25), (1366, r2 + 25)],
        "ctrl",
        "modal-up: min_containers",
        both=True,
        lpos=(1200, r2 + 16),
    )
    c.a("batch", "bapi", "req", "Bearer key", badge=7, lpos=(330, r4 - 10), bpos=(250, r4 - 40))
    c.path(
        [(560, c.nodes["bapi"]["top"]), (560, r3 + 10), (c.edge("sqs", "r")[0], r3 + 10)],
        "async",
        "tasks",
        lpos=(450, r3),
        ls=16,
    )
    c.path(
        [(c.edge("bapi", "r")[0], r4), (820, r4), (820, c.nodes["s3"]["bottom"])],
        "req",
        "files",
        lpos=(830, 690, "start"),
    )
    c.a("sqs", "worker", "async", "pull", lpos=(340, 462, "start"))
    c.path(
        [(330, c.nodes["worker"]["top"]), (330, 185), (c.edge("gw", "l")[0], 185)],
        "req",
        "X-Priority: batch",
        badge=8,
        lpos=(340, 255, "start"),
        bpos=(310, 255),
    )
    return c


# ====================================================================================================
def fig_chat() -> Fig:
    """One online request through the gateway code: every refusal and the stream."""
    c = Fig(960)
    c.kind_names["ctrl"] = "shared state or metrics"
    bot = c.legend(
        [
            "POST /v1/chat/completions or /v1/embeddings, Bearer key",
            "KeyStore: key to department (Principal); unknown key: 401",
            "Router: model to pool; prompt of 3000 tokens or more: llm-long",
            "FairShareLimiter: over the department's share: 429 + Retry-After",
            "QueueGate: a slot now, or wait up to T; then 503 + Retry-After",
            "StreamRelay: call the pool; one retry before the first byte",
            "Frames to SSE; status queued / running only if the key opts in",
            "Always (also on disconnect): slot back, TTFT / TPOT recorded",
        ],
        ("req", "fail", "ctrl"),
        note="T = 30 s with Redis (stack, laptop + Modal), 0 on Lambda (no queue); 90 s while the pool has "
        "no replica (a cold start). Chat waits before batch.",
    )
    c.group(
        200,
        10,
        1530,
        bot,
        "Gateway process (src/serve/core/gateway/service.py, one copy of N)",
        stroke=TEAL,
        dash="6,4",
    )
    r1, r2, r3, rf = 150, 470, 650, 300
    bw, bh = 230, 96
    c.n("client", 90, r1, "client", "App", ["OpenAI SDK"], size=56)
    c.box("app", 330, r1, 200, bh, "apps/gateway", ["app.py: HTTP"], badge=1)
    c.box("auth", 580, r1, bw, bh, "KeyStore.lookup", ["key to department"], badge=2)
    c.box("route", 845, r1, bw, bh, "Router.pool_for", ["model, prompt length"], badge=3)
    c.box("limit", 1110, r1, bw, bh, "FairShareLimiter", ["weighted share, 3x cap"], badge=4)
    c.box("gate", 1385, r1, bw, bh, "QueueGate", ["slot, or wait up to T", "SSE status: queued"], badge=5)
    c.n("store", 1625, r1, "redis", "Slot ledger", ["Redis (Lua) or", "DynamoDB (no queue)"], size=56)
    red = "#fdecea"
    c.box("e401", 580, rf, 200, 62, "401", ["invalid api key"], color=k.RED, fill=red)
    c.box("e404", 845, rf, 200, 62, "404", ["unknown model"], color=k.RED, fill=red)
    c.box("e429", 1110, rf, 200, 62, "429 + Retry-After", ["your department's share"], color=k.RED, fill=red)
    c.box("e503", 1330, rf + 20, 190, 62, "503 + Retry-After", ["waited T, no slot"], color=k.RED, fill=red)
    c.box(
        "relay",
        1385,
        r2,
        bw,
        bh,
        "StreamRelay.run",
        ["Upstream.stream (HTTP)", "1 retry before 1st byte"],
        badge=6,
    )
    c.n("pool", 1625, r2, "modal", "Pool URL", ["Modal L4 or", "fake engine"], size=56)
    c.box("sse", 1060, r2, bw, bh, "Frames to SSE", ["apps/gateway/sse.py", "data, status"], badge=7)
    c.box("leave", 1385, r3, bw, bh, "finally", ["QueueGate.leave:", "slot back"], badge=8)
    c.box("tele", 1060, r3, bw, bh, "Telemetry.record", ["TTFT, TPOT,", "queue wait, status"])
    c.n(
        "prom", 760, r3, "prometheus", "Prometheus", ["histograms on /metrics", "(memory on Lambda)"], size=52
    )

    for a, b in (
        ("client", "app"),
        ("app", "auth"),
        ("auth", "route"),
        ("route", "limit"),
        ("limit", "gate"),
    ):
        c.a(a, b)
    for a, b in (("auth", "e401"), ("route", "e404"), ("limit", "e429")):
        c.a(a, b, "fail")
    c.path([(1305, r1 + bh / 2), (1305, rf + 20 - 31)], "fail")
    c.a("gate", "store", "ctrl", both=True)
    c.text(1549, r1 - 30, "acquire,", 15, "normal", "middle", "#37474f", True, halo=True)
    c.text(1549, r1 - 12, "release", 15, "normal", "middle", "#37474f", True, halo=True)
    c.path([(1450, r1 + bh / 2), (1450, r2 - bh / 2)], "req", "granted", lpos=(1460, 330, "start"))
    c.a("relay", "pool", "req", "SSE", both=True)
    c.a("relay", "sse", "req", "chunks")
    c.path(
        [(c.edge("sse", "l")[0], r2), (90, r2), (90, c.nodes["client"]["bottom"])],
        "req",
        "text/event-stream (or JSON)",
        lpos=(520, r2 - 10),
    )
    c.a("relay", "leave", "req", "stream ends")
    c.a("leave", "tele", "req")
    c.a("tele", "prom", "ctrl")
    return c


# ====================================================================================================
def fig_batch() -> Fig:
    """The batch job on AWS: file in, tasks through SQS, results back, sweeper and DLQ."""
    c = Fig(1180)
    bot = c.legend(
        [
            "POST /v1/files: the .jsonl goes to S3 (100 MB, 50,000 lines at most)",
            "POST /v1/batches: validating, one SQS task per line, in_progress",
            "SQS starts the worker with one task (2 at once)",
            "It calls the gateway with the department's key, X-Priority: batch",
            "One result blob per task in S3, counted once; then the task is acked",
            "429 / 503 / 5xx: sent again with backoff; after 6 tries the DLQ",
            "The last task: finalizing, output.jsonl + errors.jsonl, completed",
            "Every 5 min the sweeper expires (24 h) or finishes idle batches",
            "GET /v1/batches/{id}, then GET /v1/files/{id}/content",
        ],
        ("req", "async", "ctrl", "fail"),
        note="A 400 is not retried: it goes to errors.jsonl. Redrive from the DLQ is design only "
        "(no script).",
    )
    c.group(10, 10, 200, bot, "Clients", stroke=GREY, dash="6,4")
    c.aws(224, 10, 1470, bot)
    c.group(1494, 10, 1710, bot, "Outside AWS", stroke=SLATE, dash="6,4")

    r1, r2, r3, r4 = 160, 380, 590, 760
    c.n("batch", 105, r1, "client", "Batch job", [".jsonl file"], size=56)
    c.n("bapi", 420, r1, "lambda", "llmep-batch-api", ["validate, enqueue"])
    c.n("sqs", 720, r1, "sqs", "llmep-batch-tasks", ["visibility 360 s"])
    c.n("worker", 1010, r1, "lambda", "llmep-worker", ["1 task per call"])
    c.n("gw", 1300, r1, "lambda", "llmep-gateway", ["batch priority"])
    c.n("pool", 1602, r1, "modal", "Modal pool", ["L4, SGLang"], size=56)
    c.rect(290, 300, 860, 470, stroke=AZBLUE, dash="6,4", fill="#f5f9fc", sw=1.8, rx=8)
    c.text(302, 320, "batch state", 15.5, "bold", "start", AZBLUE)
    c.icon(440, r2, "s3", 52)
    c.text(440, r2 + 46, "S3 llmep-batches-<account>", 16.5, "bold", "middle", INK, halo=True)
    c.text(440, r2 + 64, "input, results, output", 15, "normal", "middle", SUB, halo=True)
    c.icon(720, r2, "dynamodb", 52)
    c.text(720, r2 + 46, "llmep-batches", 16.5, "bold", "middle", INK, halo=True)
    c.text(720, r2 + 64, "status, counts", 15, "normal", "middle", SUB, halo=True)
    c.nodes["state"] = dict(x=575, y=r2, w=285, h=85, top=300, bottom=470)
    c.n("dlq", 1300, r2, "sqs", "llmep-batch-tasks-dlq", ["kept 14 days"], dlq=True, size=56)
    c.n("eb", 420, r3, "eventbridge", "EventBridge", ["rate(5 minutes)"], size=56)
    c.n("sweeper", 720, r3, "lambda", "llmep-sweeper", ["stale after 300 s"], size=56)
    c.n("cw", 1300, r3, "cloudwatch", "CloudWatch alarm", ["DLQ not empty"], size=52)
    c.n("sns", 1300, r4, "sns", "SNS llmep-alerts", [], size=52)
    c.n("op", 1602, r4, "users", "Operator", ["e-mail"], size=52)

    c.a("batch", "bapi", "req", "upload, create", badge=1, both=True, lpos=(305, r1 - 10))
    c.step(262, r1 + 30, 9)
    c.path([(420, c.nodes["bapi"]["bottom"]), (420, 300)], "req", "file", lpos=(430, 280, "start"))
    c.a("bapi", "sqs", "async", "tasks", badge=2)
    c.a("sqs", "worker", "async", "trigger", badge=3)
    c.a("worker", "gw", "req", "call", badge=4, both=True)
    c.a("gw", "pool", "req", "SSE / JSON", both=True, lpos=(1395, r1 - 10))
    c.path(
        [(995, c.nodes["worker"]["bottom"]), (995, r2), (860, r2)],
        "req",
        "result, count",
        badge=5,
        lpos=(930, r2 - 10),
        bpos=(930, r2 - 40),
    )
    c.path(
        [(1025, c.nodes["worker"]["bottom"]), (1025, r2), (c.edge("dlq", "l")[0], r2)],
        "fail",
        "6 tries",
        badge=6,
        lpos=(1130, r2 - 10),
        bpos=(1130, r2 - 40),
    )
    c.step(800, 330, 7)
    c.a("eb", "sweeper", "ctrl", badge=8)
    c.path([(720, c.nodes["sweeper"]["top"]), (720, 470)], "req", both=True)
    c.a("dlq", "cw", "fail", "alarm")
    c.a("cw", "sns", "fail")
    c.a("sns", "op", "fail", "e-mail", lpos=(1400, r4 - 10))

    # lifecycle strip
    y0 = 830
    c.lane(250, y0, "Batch status (core/batch/lifecycle.py)", AZBLUE)
    xs = [340, 590, 840, 1090]
    for x, s in zip(xs, ["validating", "in_progress", "finalizing", "completed"], strict=True):
        c.box("s_" + s, x, y0 + 50, 190, 46, s, ts=17, color=AZBLUE)
    for a, b in zip(xs, xs[1:], strict=False):
        c.arrow([(a + 95, y0 + 50), (b - 95, y0 + 50)])
    c.text(
        250,
        y0 + 108,
        "failed: invalid file, or a step fails  ·  expired: in_progress past 24 h (sweeper)  "
        "·  cancelled: POST /v1/batches/{id}/cancel",
        16,
        "normal",
        "start",
        SUB,
    )
    return c


# ====================================================================================================
def fig_scaling() -> Fig:
    """The scaling loop in its two forms: alerts (containers) and a scheduled tick (AWS)."""
    c = Fig(1110)
    c.kind_names["ctrl"] = "control loop or state write"
    bot = c.legend(
        [
            "Prometheus scrapes the pool gauges of every gateway copy, 5 s",
            "A rule holds for its for: (demo 15 s / 90 s; prod 1 / 10 min)",
            "Alertmanager posts it; the scaler decides within cooldowns",
            "It sets min_containers; Modal starts SGLang on an L4",
            "Reconcile, every few s: capacity = ready replicas x 8 slots",
            "On AWS EventBridge starts the scaler each minute",
            "Each look reads the slot ledger: load, refusals, memory",
            "It raises overload / idle itself and sets the replicas",
        ],
        ("req", "ctrl"),
        note="Modal's own load-based scaling is off (target_concurrency 0); max_containers 4 is the hard "
        "ceiling. A WarmSchedule can raise the floor before a known peak.",
    )
    c.group(
        10,
        10,
        1322,
        470,
        "CONTAINERS (serve-stack, serve-modal-up): alert-driven",
        stroke=AZBLUE,
        dash="6,4",
        icon="docker",
    )
    c.aws(10, 494, 1322, bot, "Region ap-southeast-1: scheduled tick, no Prometheus")
    c.group(1346, 10, 1710, bot, "Modal", stroke="#16181d", dash="6,4", icon="modal")

    ya, yb = 170, 650
    c.n("gw", 120, ya, "app", "gateway", ["pool_in_flight,", "pool_capacity,", "oldest wait"])
    c.n("prom", 400, ya, "prometheus", "Prometheus", ["scrape every 5 s"], size=56)
    c.box(
        "rules",
        690,
        ya,
        300,
        120,
        "compose/rules.yml",
        ["Overload: wait > 5 s or", "in-flight > 70%, for 15 s", "Idle: < 10%, for 90 s"],
        color=ORANGE,
    )
    c.n("am", 960, ya, "alertmanager", "Alertmanager", ["webhook"], size=56)
    c.n("scaler", 1200, ya, "app", "scaler :8090", ["cooldown up 20 s,", "down 60 s"])
    c.n("redis", 1200, 380, "redis", "Redis capacity:{pool}", [], size=48, ts=17)
    c.a("prom", "gw", "ctrl", "scrape", badge=1)
    c.a("prom", "rules", "ctrl", badge=2)
    c.a("rules", "am", "ctrl", "fires")
    c.a("am", "scaler", "ctrl", "POST /alerts", badge=3)
    c.a("scaler", "redis", "ctrl", "write", badge=5)

    c.n("eb", 160, yb, "eventbridge", "EventBridge", ["rate(1 minute)"], size=56)
    c.n("sl", 520, yb, "lambda", "llmep-scaler", ["looks for 45 s,", "55 s timeout"])
    c.n("adm", 520, 822, "dynamodb", "llmep-admission", ["slots, refusals / min,", "scaler memory"], size=52)
    c.box(
        "tick",
        960,
        yb,
        340,
        120,
        "ScalerService.tick",
        ["overload: load 30 s, or a refusal", "idle: 300 s quiet", "cooldown up 60 s, down 300 s"],
        color=ORANGE,
    )
    c.n("gwl", 960, 822, "lambda", "llmep-gateway", ["refusal counted per min"], size=52)
    c.a("eb", "sl", "ctrl", "start", badge=6)
    c.a("sl", "adm", "ctrl", "read / write", badge=7, both=True)
    c.a("sl", "tick", "ctrl", badge=8)
    c.a("gwl", "adm", "ctrl", "slots, refusals")

    # pool
    c.rect(1366, 62, 1690, bot - 20, stroke="#16181d", fill="#f6fdf3", sw=2, rx=8)
    c.text(1528, 92, "llmep-llm-short", 18, "bold", "middle", INK)
    c.text(1528, 112, "min_containers set by the scaler", 15, "normal", "middle", SUB)
    for i, (y, lab) in enumerate(((210, "ready"), (360, "ready"), (520, "starting"), (680, "off"))):
        op = "" if i < 2 else ' opacity="0.45"'
        c.out.append(f"<g{op}>")
        c.icon(1460, y, "gpu", 54, "L4")
        c.out.append("</g>")
        c.text(1500, y - 4, f"replica {i + 1}: {lab}", 16, "bold", "start", INK)
        c.text(1500, y + 16, "SGLang, Qwen3-4B", 15, "normal", "start", SUB)
    c.text(1528, 760, "cold start: ~4 min,", 15.5, "bold", "middle", INK)
    c.text(1528, 780, "~50 s with a GPU snapshot", 15, "normal", "middle", SUB)
    c.nodes["pool"] = dict(x=1528, y=400, w=162, h=400, top=62, bottom=bot - 20)
    c.path(
        [(c.edge("scaler", "r")[0], ya), (1366, ya)],
        "ctrl",
        "set",
        badge=4,
        lpos=(1300, ya - 10),
        bpos=(1300, ya - 40),
    )
    c.path(
        [(1366, 300), (1290, 300), (1290, 380), (c.edge("redis", "r")[0], 380)],
        "ctrl",
        "ready",
        lpos=(1280, 344, "end"),
    )
    c.path(
        [(c.edge("tick", "r")[0], yb), (1366, yb)],
        "ctrl",
        "min_containers; ready",
        both=True,
        lpos=(1215, yb - 10),
    )
    return c


# ====================================================================================================
def fig_deploy() -> Fig:
    """Where each piece runs in each of the four ways to start the endpoint."""
    c = Fig(720)
    cols = [
        (
            "docker",
            "make serve-stack",
            "docker/compose.serve.yml, profile stack",
            AZBLUE,
            [
                "one image (docker/Dockerfile.serve)",
                "gateway :18080",
                "batch-api :18081",
                "scaler :18090",
                "batch-worker",
                "fake-engine (no GPU)",
                "redis, localstack",
                "prometheus, alertmanager",
            ],
        ),
        (
            "docker",
            "make serve-modal-up",
            "scripts/serve/modal_stack.py",
            AZBLUE,
            [
                "Docker: redis, localstack,",
                "prometheus-modal,",
                "alertmanager-modal",
                "Host: gateway, scaler,",
                "batch-api, worker",
                "Pool: on Modal (deployed",
                "before, never by it)",
            ],
        ),
        (
            "docker",
            "Serverless on a laptop",
            "docker/compose.serve-serverless.yml",
            AZBLUE,
            [
                "DynamoDB Local, LocalStack",
                "init (two tables)",
                "gateway, batch-api,",
                "batch-worker,",
                "scaler (tick loop)",
                "fake-engine",
                "scripts/serve/serverless_smoke.py",
            ],
        ),
        (
            "terraform",
            "AWS (applied once)",
            "src/ops/serve/aws/terraform",
            k.PURPLE,
            [
                "build.py: app.zip + 2 dep layers",
                "5 Lambdas, 2 Function URLs",
                "2 DynamoDB tables, 1 bucket",
                "SQS queue + DLQ",
                "2 EventBridge rules",
                "alarm, SNS, budget",
                "5 IAM roles, 3 config layers",
                "SSM token: by hand",
            ],
        ),
    ]
    x0, cw, gap, top, hgt = 24, 398, 20, 24, 360
    for i, (icon, title, src, color, lines) in enumerate(cols):
        x = x0 + i * (cw + gap)
        c.rect(x, top, x + cw, top + hgt, stroke=color, fill="#fff", sw=2, rx=8)
        c.icon(x + 40, top + 44, icon, 48)
        c.text(x + 76, top + 40, title, 19, "bold", "start", INK)
        c.text(x + 76, top + 62, src, 14.5, "normal", "start", SUB)
        for j, ln in enumerate(lines):
            c.text(x + 24, top + 112 + j * 27, ln, 16.5, "normal", "start", INK)
        c.nodes[f"col{i}"] = dict(
            x=x + cw / 2, y=top + hgt / 2, w=cw / 2, h=hgt / 2, top=top, bottom=top + hgt
        )
    my = 520
    c.rect(24, my - 70, 1696, my + 120, stroke="#16181d", fill="#f6fdf3", sw=2, rx=8)
    c.icon(64, my - 30, "modal", 48)
    c.text(100, my - 26, "Modal: the GPU pool (src/ops/serve/modal/pool.py)", 19, "bold", "start", INK)
    c.text(
        100,
        my - 4,
        "LLMEP_POOL=llm-short modal deploy src/ops/serve/modal/pool.py  ·  "
        "src/ops/serve/modal/down.py stops every llmep-* app",
        15.5,
        "normal",
        "start",
        SUB,
    )
    for i, (lab, sub) in enumerate((("replica 1", "SGLang, Qwen3-4B"), ("replica 2", "up to 4"))):
        x = 180 + i * 260
        c.icon(x, my + 62, "gpu", 52, "L4")
        c.text(x + 36, my + 58, lab, 16, "bold", "start", INK)
        c.text(x + 36, my + 78, sub, 15, "normal", "start", SUB)
    c.icon(780, my + 62, "modal", 44)
    c.text(812, my + 58, "Volume bench-models", 16, "bold", "start", INK)
    c.text(812, my + 78, "weights, filled by src/ops/modal/app.py::setup", 15, "normal", "start", SUB)
    c.icon(1290, my + 62, "key", 44)
    c.text(1322, my + 58, "Proxy auth token", 16, "bold", "start", INK)
    c.text(1322, my + 78, ".env.modal (git-ignored), tfvars", 15, "normal", "start", SUB)
    for i in (1, 3):
        x = c.nodes[f"col{i}"]["x"]
        c.path(
            [(x, top + hgt), (x, my - 70)],
            "req",
            "calls the pool",
            lpos=(x + 10, (top + hgt + my - 70) / 2 + 6, "start"),
        )
    c.text(
        24,
        696,
        "Make targets: docker/serve.mk (serve-stack, serve-e2e, serve-chaos, serve-modal-up, "
        "serve-integration). The AWS stack is applied by hand: terraform plan, then apply.",
        15,
        "normal",
        "start",
        GREY,
        italic=True,
    )
    return c


# ====================================================================================================
def fig_trust() -> Fig:
    """Who may call what: keys, tokens, IAM roles, the private bucket, where the secrets live."""
    c = Fig(920)
    c.kind_names["ctrl"] = "uses a secret or a permission"
    bot = c.legend(
        [
            "Function URLs are public (auth NONE): the API key is the only gate",
            "Key to department; 401 if unknown; batch files are per department",
            "Gateway to Modal: proxy auth token; a call without it is refused",
            "Scaler to Modal API: token from Parameter Store (SecureString)",
            "One IAM role per function: only its table, bucket, queue, parameters",
            "Bucket private: public access blocked, SSE AES256, 14-day expiry",
            "Keys, proxy secret: tfvars + local state, rendered into config layers",
        ],
        ("req", "ctrl"),
    )
    c.group(10, 10, 200, bot, "Clients, operator", stroke=GREY, dash="6,4")
    c.aws(224, 10, 1322, bot)
    c.group(1346, 10, 1710, bot, "Modal", stroke="#16181d", dash="6,4", icon="modal")
    r1, r2, r3 = 160, 380, 600
    c.n("apps", 105, r1, "client", "Apps", ["Bearer sk-..."], size=56)
    c.n("batch", 105, r2, "client", "Batch jobs", ["Bearer sk-..."], size=56)
    c.n(
        "key",
        105,
        r3,
        "key",
        "Terraform state",
        ["llmep.tfvars,", "local state: keys,", "proxy secret"],
        size=52,
        ss=15,
        badge=7,
    )
    c.n("gw", 460, r1, "lambda", "llmep-gateway", ["key to department", "(config layer)"])
    c.n("bapi", 460, r2, "lambda", "llmep-batch-api", ["files per department"])
    c.n(
        "ssm",
        460,
        r3,
        "ssm",
        "Parameter Store",
        ["/llmep/modal-token-id,", "-secret (SecureString)"],
        size=52,
    )
    c.n("sl", 800, r3, "lambda", "llmep-scaler", ["Modal SDK"])
    c.n(
        "s3",
        750,
        r2,
        "s3",
        "S3 llmep-batches-<account>",
        ["public access blocked,", "SSE AES256, 14 days"],
        size=52,
    )
    c.box(
        "perm",
        1125,
        r2,
        350,
        200,
        "5 IAM roles, least privilege",
        [
            "gateway: admission table",
            "batch-api: batches, bucket, SQS send",
            "worker: batches, bucket, SQS + DLQ",
            "sweeper: batches, bucket",
            "scaler: admission, 2 parameters",
        ],
        color=k.RED,
        ss=15,
        badge=5,
    )
    c.box(
        "proxy",
        1528,
        r1,
        300,
        110,
        "Proxy auth",
        ["requires_proxy_auth", "Modal-Key, Modal-Secret"],
        color="#16181d",
    )
    c.n("api", 1528, r3, "modal", "Modal API", ["set min_containers,", "read ready count"], size=56)
    c.a("apps", "gw", "req", "public Function URL", badge=1, lpos=(320, r1 - 10))
    c.a("batch", "bapi", "req", "public Function URL", badge=2, lpos=(320, r2 - 10))
    c.a("gw", "proxy", "req", "HTTPS + proxy token", badge=3)
    c.a("ssm", "sl", "ctrl", "first call", badge=4)
    c.a("sl", "api", "req", "Modal token", lpos=(1150, r3 - 10))
    c.a("bapi", "s3", "req", "owner = department", badge=6)
    return c


# ====================================================================================================
def fig_ports() -> Fig:
    """Ports in core and the adapter each deployment plugs in (composition roots: apps/*/entrypoint.py)."""
    rows = [
        ("Admission", "InMemoryAdmission", "RedisAdmission (Lua)", "DynamoAdmission (no queue)"),
        ("UsageStore", "InMemoryUsageStore", "RedisUsageStore", "DynamoUsageStore"),
        ("KeyStore", "InMemoryKeyStore", "InMemoryKeyStore (config)", "InMemoryKeyStore (layer)"),
        ("Upstream", "FakeUpstream", "HttpUpstream", "HttpUpstream (Modal)"),
        ("Telemetry", "InMemoryTelemetry", "PrometheusTelemetry", "InMemoryTelemetry"),
        ("Scaler", "InMemoryScaler", "InMemoryScaler / ModalScaler", "ModalScaler"),
        ("ScalerStateStore", "RamScalerState", "RamScalerState", "DynamoScalerState"),
        ("BatchStore", "InMemoryBatchStore", "RedisBatchStore", "DynamoBatchStore"),
        ("TaskQueue", "InMemoryTaskQueue", "SqsTaskQueue (LocalStack)", "SqsTaskQueue"),
        ("BlobStore", "InMemoryBlobStore", "S3BlobStore (LocalStack)", "S3BlobStore"),
        ("GatewayClient", "fake in tests", "HttpGatewayClient", "HttpGatewayClient"),
    ]
    rh, top = 52, 150
    c = Fig(top + rh * len(rows) + 150)
    c.kind_names["dns"] = "implements"
    xs = [40, 330, 690, 1060, 1430]
    heads = [
        ("port (core/ports)", None),
        ("memory: tests, dev", "app"),
        ("containers: Redis, LocalStack", "docker"),
        ("AWS serverless", "aws"),
    ]
    c.rect(
        20, 20, xs[1] - 20, top + rh * len(rows) + 10, stroke=ORANGE, dash="6,4", fill="#fff8f0", sw=1.8, rx=8
    )
    c.text(36, 46, "CORE · standard library only", 16, "bold", "start", ORANGE)
    c.rect(xs[1] - 6, 20, W - 20, top + rh * len(rows) + 10, stroke=TEAL, dash="6,4", sw=1.8, rx=8)
    c.text(
        xs[1] + 10,
        46,
        "ADAPTERS · the only place a vendor SDK is imported (tests/serve/test_architecture.py)",
        16,
        "bold",
        "start",
        TEAL,
    )
    for i, (h, icon) in enumerate(heads):
        x = xs[i]
        if icon == "aws":
            c.out.append(f'<image href="{k.uri("aws")}" x="{x}" y="{top - 64}" width="44" height="30"/>')
        elif icon:
            c.icon(x + 18, top - 50, icon, 34)
        c.text(x + (52 if icon else 0), top - 42, h, 18, "bold", "start", INK)
    for j, row in enumerate(rows):
        y = top + j * rh
        if j % 2 == 0:
            c.rect(xs[1] - 4, y, W - 22, y + rh, stroke="none", fill="#f4f7f8", sw=0)
        c.rect(
            xs[0] - 10, y + 7, xs[0] + 250, y + rh - 7, stroke=ORANGE, dash="5,4", fill="#fff", sw=1.6, rx=6
        )
        c.text(xs[0] + 120, y + 32, row[0], 17, "bold", "middle", INK)
        c.arrow([(xs[1] - 6, y + rh / 2), (xs[0] + 252, y + rh / 2)], color=SLATE, dash="3,4")
        for i, cell in enumerate(row[1:], 1):
            c.text(xs[i] + 6, y + 32, cell, 16.5, "normal", "start", INK)
    yb = top + rh * len(rows) + 40
    c.not_built(
        xs[3] - 10,
        yb,
        W - 20,
        yb + 64,
        "AwsScaler: one Auto Scaling Group per pool",
        ["code and tests only; no GPU instances in Terraform"],
        ts=16,
        ss=14.5,
    )
    c.text(
        40,
        yb + 30,
        "Adding a vendor: a new adapter + one line in apps/*/entrypoint.py; core does not change.",
        16,
        "normal",
        "start",
        INK,
    )
    c.text(
        40,
        yb + 54,
        "Every adapter of a port passes the same contract test (tests/serve/contract/).",
        16,
        "normal",
        "start",
        INK,
    )
    c.arrow([(xs[0] + 40, yb + 92), (xs[0] + 90, yb + 92)], color=SLATE, dash="3,4")
    c.text(xs[0] + 100, yb + 97, "implements (adapter to port)", 16, "normal", "start", INK)
    return c


FIGS = {
    "aws": fig_aws,
    "stack": fig_stack,
    "chat": fig_chat,
    "batch": fig_batch,
    "scaling": fig_scaling,
    "deploy": fig_deploy,
    "trust": fig_trust,
    "ports": fig_ports,
}


def main(names: list[str]) -> None:
    for name in names or list(FIGS):
        for mode in ("color", "bw"):
            k.set_mode(mode)
            png = FIGS[name]().save(OUT / f"serve-{name}-{mode}.png")
            print("wrote", png.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
