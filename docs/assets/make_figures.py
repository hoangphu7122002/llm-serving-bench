"""README figure (AWS-diagram style).  python docs/assets/make_figures.py   (needs Google Chrome)
Facts: README flow, src/{workload,measure,predict,report}, configs/workloads, configs/engines/*.yaml, docs/results."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from awsfig import GREY, INK, TEAL, Fig  # noqa: E402

c = Fig(1600, 660, HERE / "icons")
c.title("Triton: from a workload to the maximum users per SLO tier",
        "a capacity search drives simulated users against one engine on 1-4 L4 GPUs and measures every token")

c.group(20, 110, 640, 400, "Load (src/workload)", stroke=GREY, dash="6,4")
c.group(680, 110, 940, 400, "GPU box: 1-4 x L4", stroke=INK, icon="onprem/compute/server")
c.group(980, 110, 1340, 400, "Measure (src/measure)", stroke=TEAL, dash="7,5")
c.group(1370, 110, 1580, 400, "Search", stroke=GREY, dash="6,4")

c.node(100, 230, "generic/storage/storage", "Workload spec", ["configs/workloads/", "+ traces"], size=48)
c.node(300, 230, "programming/language/python", "Prompts", ["token-exact,", "real text"], size=48)
c.node(530, 230, "onprem/client/users", "User simulator", ["U users: send,", "stream, think"], size=48)
c.node(810, 230, "aws/ml/sagemaker-model", "Engine", ["SGLang / vLLM /", "TRT-LLM"], size=50)
c.node(1060, 230, "programming/language/python", "Token times", ["TTFT, TPOT, ITL"], size=48)
c.node(1270, 230, "generic/storage/storage", "SLO share", ["requests meeting", "the SLO"], size=48)
c.node(1475, 230, "programming/language/python", "Capacity search", ["double,", "then bisect"], size=48)
c.node(1475, 520, "generic/storage/storage", "Max users", ["strict / standard /", "relaxed"], size=48)

for x0, x1 in ((135, 265), (335, 495), (565, 775), (845, 1025), (1095, 1235), (1305, 1440)):
    c.arrow([(x0, 230), (x1, 230)])
c.plate(670, 222, "requests", 14)
c.plate(935, 222, "tokens", 14)
c.arrow([(1475, 322), (1475, 490)])
c.plate(1475, 375, "edge per tier", 14)
c.arrow([(1475, 203), (1475, 168), (530, 168), (530, 200)], color=GREY, dash="7,5")
c.plate(1130, 163, "next load level U", 14)
for i, x in enumerate((100, 300, 530, 810, 1060, 1270, 1475)):
    c.step(x + 28, 195, i + 1)
c.step(1500, 470, 8)

c.legend_steps(40, 470, [
    "Workload spec and traces define the request mix",
    "Prompts are built token-exact from real text",
    "The user simulator sends, streams and thinks",
    "The engine (configs/engines/) serves on 1-4 L4",
    "Per-token timestamps give TTFT, TPOT, ITL",
    "Share of requests that meet the SLO tier",
    "Capacity search doubles U, then bisects",
    "Max users per tier: strict, standard, relaxed",
], cols=2, colw=560)
c.legend_arrows(1180, 560, [("request / data", INK, ""), ("search loop", GREY, "7,5")], lh=24)
c.save(HERE / "benchmark")
