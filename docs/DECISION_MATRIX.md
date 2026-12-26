# RAG Architecture Decision Matrix

Use this matrix when selecting a RAG framework for a real engineering project.

| Requirement | Best Pick | Runner-Up | Why |
|---|---|---|---|
| Full Python control, custom retrieval/eval pipeline | **LangChain (#1)** | **LangGraph (#2)** | Clean LCEL composability, zero server overhead, deterministic unit testing. |
| Query routing, CRAG rewrite loops, Self-RAG hallucination checks | **LangGraph (#2)** | **Dify (#7)** | Explicit typed cyclic state machine with bounded retries & `MemorySaver` checkpoints. |
| Fast visual prototyping + REST/SSE API (1 container) | **Flowise (#3)** | **Dify (#7)** | Minimal ~500 MB RAM footprint, decoupled Document Stores, 1-click JSON templates. |
| Ready-to-use team/personal private workspace UI | **AnythingLLM (#4)** | **Flowise (#3)** | Embedded LanceDB (zero extra DBs), strict `query` mode, document pinning, threads. |
| Real-time changing docs (zero re-ingest lag) | **Pathway (#5)** | Custom Kafka + Qdrant | Rust differential dataflow updates vector index live on file create/modify/delete. |
| Air-gapped / zero-egress requirement | **PrivateGPT (#6)** | **AnythingLLM (#4)** | Explicit `offline_mode: true`, logical multi-tenant Qdrant collections, window expansion. Offline mode alone does not provide HIPAA compliance. |
| Enterprise LLMOps studio, RBAC, prompt versioning, workflow DSL | **Dify (#7)** | **Flowise (#3)** | Dual-key Dataset vs App privilege separation, built-in Hit Testing, YAML DSL export. |
| Scanned PDFs, dense financial tables, OCR layout parsing | **RAGFlow (#8)** | Docling + **LangGraph (#2)** | Purpose-built DeepDoc layout parser with visual bounding-box citations. |
| Production quality gate (Reranking + RAGAS-style eval + Tracing + Guardrails) | **Production RAG (#9)** | Combine with #1/#2 | Cross-encoder/LLM Stage-2 reranking, 4-metric RAGAS-style eval, span tracing, baseline regex prompt-injection filters. |

## Hardware Sizing Quick Guide (Apple Silicon 16 GB RAM)
- **Always safe concurrently:** `#1 LangChain`, `#2 LangGraph`, `#9 Production RAG` (~150–300 MB each) + **Ollama (`qwen2.5:3b` + `nomic-embed-text`, ~2.3 GB)**.
- **Run 1 Docker stack at a time:** `#3 Flowise` (~600 MB), `#4 AnythingLLM` (~700 MB), `#5 Pathway` (~600 MB), `#6 PrivateGPT` (~1–4 GB), `#7 Dify` (~4–6 GB, or use Dify Cloud Free Sandbox at 0 MB local RAM).
- **Dedicated session (close browser tabs / stop other containers):** `#8 RAGFlow` (~8–12 GB).
