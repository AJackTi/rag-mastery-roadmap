> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md) | 📖 [7-Day Vietnamese RAG Handbook (A–Z)](docs/RAG_HANDBOOK.vi.md)

# RAG Mastery Roadmap — 9 Standalone Hands-on Repositories

A complete, progressive **Retrieval-Augmented Generation (RAG)** engineering curriculum built as **independent, runnable repositories** — ordered from lightest code-first foundations (~300 MB RAM) to visual low-code engines, real-time streaming indexes, air-gapped local vaults, enterprise LLMOps stacks, and production reranking/evaluation/guardrails.

Every `*-rag-example` repository (#1–#7 and #9) ships with the following. **#8 `ragflow` is a fork of the upstream project** and follows its own docs, tests and Docker setup:
- **English default `README.md`** + **Vietnamese guide (`README.vi.md`)**
- **Instant offline mode** (`make demo` / `make demo-offline` — zero API keys or Docker required to learn the full lifecycle)
- **Live Ollama (Apple Silicon 16 GB RAM) & OpenAI support**
- **Automated offline pytest suites**, loopback-only security (`127.0.0.1`), and zero-secret / zero-`pickle` hygiene.

---

## 1. Complete Repository Map (Lightest → Production)

| Stage | # | Repository | Framework & Version | Core RAG Paradigm | Typical RAM (Mac 16 GB) | Offline Demo |
|---|---:|---|---|---|---|---|
| **Core** | 1 | [langchain-rag-example](https://github.com/AJackTi/langchain-rag-example) | LangChain v1.x (LCEL) | Linear Core RAG: Structure-aware chunking, Dense (Chroma) + BM25 + RRF Hybrid Search, Citations, Refusal, Hit@K & MRR | ~300 MB (API) / ~3 GB (Ollama) | `make demo` |
| **Agentic** | 2 | [langgraph-rag-example](https://github.com/AJackTi/langgraph-rag-example) | LangGraph v1.x | Cyclic Stateful Agentic RAG: Adaptive Routing, Corrective RAG (CRAG rewrite loop), Self-RAG hallucination reflection, `MemorySaver` | ~300 MB (API) / ~3 GB (Ollama) | `make demo` |
| **Visual** | 3 | [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) | Flowise `v3.1.4` | Visual Low-Code RAG + REST/SSE API: Document Store (`documentStoreVS`) decoupled from Chatflows, 1-click JSON templates, `/vectorstore/query` | ~500–700 MB (1 container) | `make demo-offline` |
| **Workspace** | 4 | [anythingllm-rag-example](https://github.com/AJackTi/anythingllm-rag-example) | AnythingLLM `v1.21.0` | All-in-One Private Workspace RAG: Embedded LanceDB, `query` vs `chat` grounding mode, Document Pinning, isolated Threads | ~500–800 MB (1 container) | `make demo-offline` |
| **Streaming** | 5 | [pathway-rag-example](https://github.com/AJackTi/pathway-rag-example) | Pathway `v0.35.0` | Real-Time Live Incremental RAG: Continuous filesystem watching (CREATE/MODIFY/DELETE without restarts), `/v1/statistics`, glob filters | ~400–800 MB (native arm64 or 1 container) | `make demo-offline` |
| **Privacy** | 6 | [privategpt-rag-example](https://github.com/AJackTi/privategpt-rag-example) | PrivateGPT `v1.0.1` | Air-Gapped Zero-Egress Local RAG: `offline_mode: true`, Qdrant logical multi-tenant collections, `expand=true` window expansion, `/v1/messages` | ~1–4 GB (with local Ollama) | `make demo-offline` |
| **Enterprise** | 7 | [dify-rag-example](https://github.com/AJackTi/dify-rag-example) | Dify `1.21.1` | Enterprise LLMOps Knowledge Pipeline: Dual-key security (Dataset vs App keys), async `indexing-status`, Hit Testing, DSL `0.7.0`, `retriever_resources` SSE | 0 MB (Cloud Sandbox) / ~4–6 GB (~15 containers) | `make demo-offline` |
| **DeepDoc** | 8 | [ragflow](https://github.com/AJackTi/ragflow) | RAGFlow | Deep Document Understanding: Complex multi-column PDFs, financial tables, OCR layout parsing, visual grounded citations | ~8–12 GB (heavy stack) | Upstream Docker |
| **Production** | 9 | [production-rag-example](https://github.com/AJackTi/production-rag-example) | Pure Python + Ollama/OpenAI | Production Engineering Capstone: Two-stage Reranking, 4-metric RAGAS-style Eval, Span Latency Tracing (JSONL + Langfuse), Direct & Indirect Prompt-Injection Guardrails (regex baseline) | ~150 MB (API) / ~3 GB (Ollama) | `make demo` |

---

## 2. How to Choose the Right RAG Stack (Decision Matrix)

See the full deep-dive in [docs/DECISION_MATRIX.md](docs/DECISION_MATRIX.md). Quick summary:

- **Building a custom Python backend where you own every line of retrieval logic?** → Start with **LangChain (#1)** for linear pipelines, upgrade to **LangGraph (#2)** when you need query routing, CRAG retries, or Self-RAG reflection.
- **Need a drag-and-drop visual RAG builder for rapid prototyping & API handoff?** → **Flowise (#3)** (1 lightweight container) or **Dify (#7)** (full enterprise LLMOps, dual-key RBAC, workflow DSL).
- **Want a turnkey private team/personal document workspace out of the box?** → **AnythingLLM (#4)** (embedded LanceDB, zero extra vector DB containers, `query` mode + document pinning).
- **Documents change every minute (live pricing, ops feeds, Slack/Drive sync)?** → **Pathway (#5)** (differential dataflow incremental indexing — zero stale batch jobs).
- **Air-gapped / zero-egress requirement (e.g. sensitive health or finance data)?** → **PrivateGPT (#6)** (`offline_mode: true` + logical multi-tenant collections + sentence-window expansion). Offline operation alone does **not** make a system HIPAA-compliant; access control, audit logging, encryption and organizational policies are still yours to provide.
- **Heavy scanned PDFs, complex tables, and visual bounding-box citations?** → **RAGFlow (#8)** (DeepDoc layout engine).
- **Hardening ANY of the above for production?** → Apply the 4 pillars in **Production RAG (#9)**: Two-stage Reranking + 4-metric RAGAS-style Eval + Span Tracing + Direct/Indirect Prompt-Injection Guardrails.

---

## 3. Observed Live Benchmarks on Apple M1 Pro (16 GB RAM, Ollama Metal GPU)

Measured locally on **Apple M1 Pro (10-core, 16 GB unified memory)** running `ollama serve` on `127.0.0.1:11434` with **`nomic-embed-text` (274 MB)** + **`qwen2.5:3b` (1.9 GB)**:

### A. `langchain-rag-example` Retrieval Lift (`fake-hash-128` vs Live `nomic-embed-text`, `eval_questions.json`)
| Mode | `fake` Hit@3 | `fake` MRR | Live `nomic-embed-text` Hit@3 | Live `nomic-embed-text` MRR | Takeaway |
|---|---:|---:|---:|---:|---|
| `vector` | 7/8 (87.5%) | 0.875 | **8/8 (100.0%)** | **0.917** | Real embeddings recovered `q01` (an exact-code `ERR-4021` query) that the hash-based `fake` stub missed. |
| `bm25` | 8/8 (100.0%) | 1.000 | **8/8 (100.0%)** | **1.000** | Highest MRR on this set; exact codes (`ERR-4021`, `SVC-AUTH-02`) excel lexically. |
| `hybrid` (RRF) | 8/8 (100.0%) | 0.917 | **8/8 (100.0%)** | **0.938** | Sits between the two here; a reasonable starting point for mixed queries, to be confirmed on your own data. |

> **Read with care:** only 8 answerable questions on a 4-document corpus. One question moves Hit@3 by 12.5 points, so this table illustrates the workflow; it does not prove that one mode is better in general.

### B. Key Lessons Observed Live with Small 3B Models (`qwen2.5:3b`)
1. **Grounded Linear RAG works great on 3B models:** On `langchain-rag-example`, `qwen2.5:3b` accurately diagnosed `ERR-4021` with verified `[incident_runbook#1]` citations and cleanly refused out-of-scope questions (`Refused: True`).
2. **Self-RAG + Fail-Closed Refusal saves you from small-model citation slips:** On `langgraph-rag-example`, when `qwen2.5:3b` omitted `[chunk_id]` tags, `check_grounding` caught it, retried, and routed fail-closed to `refuse` rather than leaking an unverified answer.
3. **3B models need non-anchoring judge prompts & deterministic rerankers:** Using `qwen2.5:3b` as a strict binary CRAG document grader (`grade_documents`) can over-reject valid chunks, and putting literal `0.0` templates in LLM-as-a-Judge prompts causes 3B models to anchor on `0.0`. Removing numeric templates in `production-rag-example` stopped that collapse: `qwen2.5:3b` with `--llm-judge` then scored **Faithfulness 0.80 / Answer Relevancy 0.85**. In the same run the deterministic metrics, which the judge does not touch, were **Hit@1 1.00 / MRR 1.00 / Context Recall 0.9108**. Note that the judge is the same model that wrote the answers, and that the code silently falls back to token overlap if a judge call fails. For production, prefer deterministic Cross-Encoder/lexical rerankers and a separate, stronger judge (7B+ or cloud).
4. **Live M1 Pro Latency Breakdown (`production-rag-example` SpanTracer, 12 live Ollama traces):**
   - Guardrails (`guardrail_input` + `guardrail_context` + `guardrail_output` combined): **~0.42 ms**
   - Stage-1 Hybrid Retrieve (`nomic-embed-text` + BM25 + RRF): **~47.7 ms avg**
   - Stage-2 Lexical Rerank (minimum sliding-window proximity): **~0.11 ms avg**
   - Stage-3 Generation (`qwen2.5:3b` Metal GPU): **~1.83 s avg** (`p50 1.47 s` / `p95 3.72 s`)

> **What "RAGAS-style" means here:** `production-rag-example` implements its own approximations and does not use the `ragas` library. Context Precision checks whether each chunk comes from the expected source file; Context Recall is token overlap with the reference answer; Faithfulness and Answer Relevancy are token overlap unless `--llm-judge` is on (Ollama only). Do not compare these numbers with scores from the official RAGAS library.

---

## 4. Recommended 4-Week Study Plan

1. **Week 1 — Foundations & Agentic Control:** Complete all labs in **#1 LangChain** and **#2 LangGraph** (first with `RAG_PROVIDER=fake`, then live with Ollama `qwen2.5:3b` + `nomic-embed-text`).
2. **Week 2 — Visual, Workspace & Streaming Engines:** Run **#3 Flowise**, **#4 AnythingLLM**, and **#5 Pathway** (remember on 16 GB RAM: run only **one** Docker stack at a time via `make down` before `make up`).
3. **Week 3 — Privacy, Enterprise & Complex PDFs:** Run **#6 PrivateGPT**, **#7 Dify** (via Dify Cloud free sandbox or self-hosted Docker), and explore **#8 RAGFlow** on multi-table PDFs.
4. **Week 4 — Production Hardening:** Run **#9 Production RAG** (`production-rag-example`), plug in your own documents, benchmark Stage-1 vs Stage-2 Reranking across all 4 RAGAS-style metrics, and inspect your JSONL/Langfuse latency traces.

## License

[MIT](LICENSE)
