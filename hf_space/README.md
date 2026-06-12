---
title: Medical RAG (Confidence-Gated)
emoji: ⚕️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Confidence-gated medical Q&A — DSPy RAG, 98.3% faithful
---

# Medical RAG — Confidence-Gated Q&A

Ask questions about 6 medical AI papers (CheXNet, ClinicalBERT, medical imaging,
skin-cancer classification, drug discovery, COVID forecasting). Answers are
claim-verified before delivery; the system abstains rather than hallucinate when
confidence is low.

**Stack:** Python · DSPy · hybrid BM25 + vector retrieval (RRF) · LLM reranking ·
local sentence-transformers embeddings · Streamlit.

This Space runs in **local mode** — chunks are bundled in `local_store/chunks.json`
and embedded in memory at startup, so no external vector database is required.
Only an LLM key is needed for generation.

## Configuration

Set these as Space **Secrets** (Settings → Variables and secrets):

| Secret | Required | Purpose |
|--------|----------|---------|
| `DEEPSEEK_API_KEY` | one of these | Generation + reranking via DeepSeek |
| `OPENROUTER_API_KEY` | one of these | Generation + reranking via OpenRouter |
| `RAG_BACKEND` | optional | `local` (default here) or `supabase` |

The default provider is DeepSeek. To use OpenRouter instead, the app reads
whichever key is present.

## Metrics

98.3% faithfulness / 96.0% answer relevancy on a 15-question RAGAS evaluation
(GPT-4o-mini judge). See the source repo for the full evaluation harness.
