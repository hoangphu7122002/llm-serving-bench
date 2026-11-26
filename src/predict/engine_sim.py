"""Step-by-step simulation of ONE engine with chunked prefill, on the paper model's step times (note 12).

What Little's law cannot see: requests queue behind other prompts (head-of-line), and every chunk of a
prompt that is prefilled delays the decode of everybody running. Each iteration takes up to `chunk` prompt
tokens from the FIFO queue (mixed batch) and one token for every running request; with no prompt waiting it
is a pure decode step. Step times come from capacity.prefill_s / decode_step_s of a calibrated GPU.
No KV-memory limit, no max-running cap, no prefix cache (not binding in our runs).
"""

from __future__ import annotations

from dataclasses import dataclass

from predict.domain.capacity import decode_step_s, prefill_s
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec
from shared.types import SLO


@dataclass(frozen=True)
class SimRequest:
    t_arrive: float
    in_tok: int
    out_tok: int
    klass: str = ""


@dataclass(frozen=True)
class SimResult:
    ttft_s: float
    tpot_s: float  # NaN for a one-token answer (cannot miss TPOT)


def simulate(requests: list[SimRequest], model: ModelSpec, gpu: GPU, chunk: int = 256) -> list[SimResult]:
    """Per-request TTFT and TPOT; `requests` sorted by arrival. Results are in the same order."""
    n = len(requests)
    t_first = [float("nan")] * n
    t_end = [float("nan")] * n
    queue: list[list[int]] = []  # [request index, prompt tokens still to prefill], FIFO
    running: list[list[int]] = []  # [request index, tokens still to generate, context length]
    t, i = 0.0, 0
    while i < n or queue or running:
        if not queue and not running and requests[i].t_arrive > t:
            t = requests[i].t_arrive  # idle until the next request
        while i < n and requests[i].t_arrive <= t:
            queue.append([i, requests[i].in_tok])
            i += 1
        kv_sum = sum(r[2] for r in running)
        finished_prefill: list[int] = []
        if queue:
            budget, tokens = chunk, 0
            while queue and budget > 0:
                take = min(budget, queue[0][1])
                queue[0][1] -= take
                budget -= take
                tokens += take
                if queue[0][1] == 0:
                    finished_prefill.append(queue.pop(0)[0])
            # the chunk's compute; weights are read inside it, the riders only add their KV reads
            t += prefill_s(model, gpu, tokens) + kv_sum * model.kv_bytes_per_token / gpu.bw_bytes_s
        else:
            t += decode_step_s(model, gpu, len(running), kv_sum / len(running))
        still = []
        for r in running:  # every request already running gets one token this iteration
            r[1] -= 1
            r[2] += 1
            if r[1] == 0:
                t_end[r[0]] = t
            else:
                still.append(r)
        running = still
        for j in finished_prefill:  # the prompt's last chunk yields the first token
            t_first[j] = t
            if requests[j].out_tok <= 1:
                t_end[j] = t
            else:
                running.append([j, requests[j].out_tok - 1, requests[j].in_tok + 1])
    out = []
    for j, q in enumerate(requests):
        tpot = (t_end[j] - t_first[j]) / (q.out_tok - 1) if q.out_tok > 1 else float("nan")
        out.append(SimResult(t_first[j] - q.t_arrive, tpot))
    return out


def attainment(requests: list[SimRequest], results: list[SimResult], slo: SLO) -> float:
    """Share of requests meeting both limits of the tier (a NaN TPOT cannot fail)."""
    ok = sum(
        r.ttft_s <= slo.ttft_for(q.klass) and not r.tpot_s > slo.tpot_s
        for q, r in zip(requests, results, strict=True)
    )
    return ok / len(requests)
