"""One schema for every request trace (F3 step 0), so steps 1–7 never care which source a row came from.

ts          float  seconds since 00:00 of the trace's first day (keeps time of day and arrival gaps)
source      str    azure-conv | azure-code | burstgpt
kind        str    the trace's own label: conv | code | api  (chat / RAG / code classes come in step 2)
in_tok      int    prompt (context) tokens
out_tok     int    generated tokens
session_id  str?   conversation id — BurstGPT conversation logs only, else null
elapsed_s   float? submit → last token, seconds — BurstGPT only, else null (gives real think time)
"""

from __future__ import annotations

from dataclasses import dataclass

COLUMNS = ("ts", "source", "kind", "in_tok", "out_tok", "session_id", "elapsed_s")


@dataclass(frozen=True)
class TraceSource:
    name: str
    url: str
    license: str
    note: str


SOURCES = {
    s.name: s
    for s in [
        TraceSource(
            "azure-conv",
            "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
            "AzureLLMInferenceTrace_conv_1week.csv",
            "CC-BY-4.0",
            "Azure LLM inference trace 2024, conversation service, 1 week (1.1 GB)",
        ),
        TraceSource(
            "azure-code",
            "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
            "AzureLLMInferenceTrace_code_1week.csv",
            "CC-BY-4.0",
            "Azure LLM inference trace 2024, code service, 1 week (0.7 GB)",
        ),
        TraceSource(
            "burstgpt",
            "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv",
            "CC-BY-4.0",
            "BurstGPT v2.0 part 3: Azure OpenAI GPT-3.5/4, 110 days, Session ID + Elapsed time (0.23 GB)",
        ),
    ]
}


def is_valid(in_tok: int, out_tok: int) -> bool:
    """A usable request: some prompt and some output. out_tok == 0 marks a failed request in BurstGPT."""
    return in_tok > 0 and out_tok > 0
