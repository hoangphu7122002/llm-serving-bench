"""Sequence diagrams of the serving endpoint (output: docs/report/figures/system/fig-seq-*-{color,bw}.png|pdf).

Simple on purpose: <= 8 messages, 2-5 words per label, one caption line, at most one alt frame.
Status of each step comes from the code in endpoint/src (checked 2026-10-24) and notes 30, 31, 33.
Run:  python seqdiag_figs.py [d1 d2 d3a d3b d4 d5a d5b d6]
"""
import sys

from seqdiag import Seq


def d1():
    s = Seq("D1", "fig-seq-chat", "Chat request, streamed", ["BUILT"],
            "The gateway checks the key and rate limit, takes a slot in Redis, relays tokens as SSE, frees the slot, records TTFT and TPOT.", x1=10.4)
    s.actor("c", "Client", "client")
    s.actor("g", "Gateway", "own")
    s.actor("r", "Redis", "store")
    s.actor("p", "LLM pool", "engine")
    s.span_start("ttft")
    s.msg("c", "g", "chat request")
    s.msg("g", "r", "acquire slot")
    s.msg("g", "p", "call pool")
    s.msg("p", "g", "first token", "res")
    s.msg("g", "c", "first SSE chunk", "res")
    s.span_end("ttft", "TTFT")
    s.span_start("tpot")
    s.msg("g", "c", "stream tokens", "res")
    s.span_end("tpot", "TPOT")
    s.msg("g", "r", "release slot")
    s.render()


def d2():
    s = Seq("D2", "fig-seq-queue", "Queue and overload", ["BUILT"],
            "Over its share: 429. No free slot: a ticket waits in Redis (chat before batch) until a slot frees, or 503 + Retry-After after T = 30 s.", x0=1.4, x1=11.9)
    s.actor("c", "Client", "client")
    s.actor("g", "Gateway", "own")
    s.actor("r", "Redis", "store")
    s.msg("c", "g", "chat request")
    s.frame("alt  [over department share]", "c", "r")
    s.msg("g", "c", "429 + Retry-After", "res")
    s.els("[no free slot, freed within 30 s]")
    s.msg("g", "r", "queue ticket")
    s.msg("r", "g", "slot granted", "async")
    s.msg("g", "c", "stream tokens", "res")
    s.els("[no free slot, wait over 30 s]")
    s.msg("g", "c", "503 + Retry-After", "res")
    s.end()
    s.render()


def d3a():
    s = Seq("D3a", "fig-seq-batch-a", "Batch: upload and run", ["BUILT"],
            "A JSONL file is stored, the batch is split into one task per line, and a worker calls the gateway at batch priority and writes the output.", x0=1.2, x1=12.1)
    s.actor("c", "Client", "client")
    s.actor("a", "Batch API", "own")
    s.actor("s", "Storage", "store")
    s.actor("q", "Task queue", "store")
    s.actor("w", "Worker", "own")
    s.actor("g", "Gateway", "own")
    s.msg("c", "a", "upload JSONL")
    s.msg("a", "s", "store input")
    s.msg("c", "a", "create batch")
    s.msg("a", "q", "split into tasks", "async")
    s.msg("q", "w", "pull task", "res")
    s.msg("w", "g", "call, batch priority")
    s.msg("g", "w", "response", "res")
    s.msg("w", "s", "write output")
    s.render()


def d3b():
    s = Seq("D3b", "fig-seq-batch-b", "Batch: retry, dead-letter, poll", ["BUILT", "DESIGN ONLY: DLQ alert, redrive"],
            "Overload errors retry with backoff and jitter up to N = 4, then the task is dead-lettered and marked failed; DLQ alert and redrive are not built.", x0=1.4, x1=11.9)
    s.actor("c", "Client", "client")
    s.actor("a", "Batch API", "own")
    s.actor("w", "Worker", "own")
    s.actor("g", "Gateway", "own")
    s.actor("q", "Queue + DLQ", "store")
    s.msg("w", "g", "call gateway")
    s.msg("g", "w", "429 / 503", "res")
    s.frame("alt  [attempts < N]", "w", "q")
    s.msg("w", "q", "retry with backoff", "async")
    s.els("[attempts = N]")
    s.msg("w", "q", "dead-letter task")
    s.end()
    s.msg("c", "a", "poll batch")
    s.msg("a", "c", "status", "res")
    s.msg("c", "a", "download results")
    s.render()


def d4():
    s = Seq("D4", "fig-seq-failure", "Replica or gateway failure", ["BUILT: retry, error frame, lease", "DESIGN ONLY: health check"],
            "Before the first token one transparent retry; after it an error frame ('regenerate'); a dead gateway loses its slot when the lease expires (120 s).", x0=1.3, x1=11.9)
    s.actor("c", "Client", "client")
    s.actor("g", "Gateway", "own")
    s.actor("r", "Redis", "store")
    s.actor("a", "Replica A", "engine")
    s.actor("b", "Replica B", "engine")
    s.frame("alt  [replica dies before first token]", "c", "b")
    s.msg("g", "a", "call replica")
    s.msg("g", "a", "health check (design)", "ctl")
    s.msg("g", "b", "retry once")
    s.msg("b", "c", "stream tokens", "res") if False else s.msg("g", "c", "stream tokens", "res")
    s.els("[replica breaks mid-stream]")
    s.msg("g", "c", "error frame", "res")
    s.els("[gateway dies]")
    s.msg("r", "r", "lease expires", "async")
    s.msg("c", "g", "client retries")
    s.end()
    s.render()


def d5a():
    s = Seq("D5a", "fig-seq-scale-a", "Scale up and down", ["BUILT", "DESIGN ONLY: drain"],
            "Up: in-flight above 70% for 60 s or queue wait p50 above 5 s (cold start 3-4 min). Down: 10 min quiet, drain up to 120 s (drain not built).", x0=1.4, x1=11.9)
    s.actor("p", "Prometheus", "tool")
    s.actor("m", "Alertmanager", "tool")
    s.actor("s", "Scaler", "own")
    s.actor("b", "Modal / AWS", "tool")
    s.actor("r", "Redis", "store")
    s.msg("p", "m", "overload alert", "async")
    s.msg("m", "s", "webhook", "ctl")
    s.msg("s", "b", "start replica")
    s.msg("b", "s", "replica ready", "res")
    s.msg("s", "r", "set capacity")
    s.frame("opt  [10 min quiet]", "s", "b")
    s.msg("s", "r", "drain (design)")
    s.msg("s", "b", "stop replica")
    s.end()
    s.render()


def d5b():
    s = Seq("D5b", "fig-seq-scale-b", "VLM on demand", ["DESIGN ONLY"],
            "The first image request starts the VLM on a borrowed LLM GPU; after 10 min idle the VLM stops and the GPU goes back to the LLM pool.", x0=1.4, x1=11.9)
    s.actor("c", "Client", "client")
    s.actor("g", "Gateway", "own")
    s.actor("s", "Scaler", "own")
    s.actor("b", "Modal / AWS", "tool")
    s.actor("v", "VLM replica", "engine")
    s.msg("c", "g", "image request")
    s.msg("g", "s", "need VLM", "async")
    s.msg("s", "b", "borrow LLM GPU")
    s.msg("b", "v", "start VLM")
    s.msg("g", "c", "status: starting", "res")
    s.msg("v", "g", "VLM ready", "res")
    s.msg("g", "c", "answer", "res")
    s.msg("s", "b", "idle 10 min: return", "ctl")
    s.render()


def d6():
    s = Seq("D6", "fig-seq-embed", "Embedding paths", ["MEASURED: query path", "DESIGN ONLY: bulk GPU borrow"],
            "Queries (about 1 call/s) share an LLM GPU. A large corpus is a batch that borrows a GPU off-peak, one checkpoint per chunk, then returns it.", x0=1.3, x1=11.9)
    s.actor("c", "Client", "client")
    s.actor("g", "Gateway", "own")
    s.actor("l", "LLM GPU", "engine")
    s.actor("w", "Batch worker", "own")
    s.actor("b", "Borrowed GPU", "engine")
    s.frame("alt  [query path]", "c", "b")
    s.msg("c", "g", "embed query")
    s.msg("g", "l", "shared GPU")
    s.msg("g", "c", "vector", "res")
    s.els("[bulk indexing]")
    s.msg("c", "w", "index corpus")
    s.msg("w", "b", "borrow GPU", "ctl")
    s.msg("w", "b", "embed chunks")
    s.msg("w", "w", "checkpoint", "async")
    s.msg("w", "b", "return GPU", "ctl")
    s.end()
    s.render()


FIGS = {"d1": d1, "d2": d2, "d3a": d3a, "d3b": d3b, "d4": d4, "d5a": d5a, "d5b": d5b, "d6": d6}

if __name__ == "__main__":
    for k in sys.argv[1:] or FIGS:
        FIGS[k]()
