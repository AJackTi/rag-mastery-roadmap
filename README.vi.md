> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# Lộ Trình Làm Chủ RAG — 9 Repo Thực Chiến Độc Lập (`rag-mastery-roadmap`)

> 📖 **Mới bắt đầu hoặc muốn nắm trọn RAG trong 1 tuần?** Đọc ngay **[Sổ Tay Toàn Diện Về RAG Tiếng Việt (7 Ngày từ A–Z)](docs/RAG_HANDBOOK.vi.md)** — tổng hợp 8 paper & tài liệu kinh điển (RAG gốc, RAG Survey, Lost in the Middle, Contextual Retrieval, CRAG, Self-RAG, RAGAS, GraphRAG), công thức BM25/RRF, mẹo tối ưu riêng cho **tiếng Việt**, bảng debug 10 lỗi production và bài tập thực chiến từng ngày!

Bộ giáo trình thực hành **Retrieval-Augmented Generation (RAG)** toàn diện gồm **9 repository độc lập**, sắp xếp từ nền tảng code-first siêu nhẹ (~300 MB RAM) đến nền tảng visual low-code, streaming real-time, air-gapped bảo mật nội bộ, LLMOps doanh nghiệp và kỹ thuật production (Reranking, RAGAS Evaluation, Tracing, Guardrails).

Các repo `*-rag-example` (#1–#7 và #9) đều có những phần dưới đây. **#8 `ragflow` là bản fork của dự án gốc**, dùng tài liệu, test và Docker riêng của dự án đó:
- **`README.md` tiếng Anh mặc định** + **`README.vi.md` tiếng Việt đầy đủ**
- **Chế độ chạy Offline tức thì** (`make demo` / `make demo-offline` — không cần API key hay Docker)
- **Hỗ trợ Ollama local (Mac 16 GB RAM) & OpenAI**
- **Bộ test pytest offline**, bind loopback chặt `127.0.0.1`, không lộ secret và không dùng `pickle`.

---

## 1. Bản đồ trọn bộ 9 Repo (Từ Nhẹ Nhất → Production)

| Chặng | # | Repository | Framework & Phiên bản | Tư duy RAG cốt lõi | RAM trên Mac 16 GB | Chạy thử Offline |
|---|---:|---|---|---|---|---|
| **Core** | 1 | [langchain-rag-example](https://github.com/AJackTi/langchain-rag-example) | LangChain v1.x (LCEL) | Linear Core RAG: Structure-aware chunking, Dense (Chroma) + BM25 + RRF Hybrid Search, Citations, Refusal, Hit@K & MRR | ~300 MB (API) / ~3 GB (Ollama) | `make demo` |
| **Agentic** | 2 | [langgraph-rag-example](https://github.com/AJackTi/langgraph-rag-example) | LangGraph v1.x | Cyclic Stateful Agentic RAG: Adaptive Routing, CRAG (grade + rewrite loop), Self-RAG reflection, `MemorySaver` | ~300 MB (API) / ~3 GB (Ollama) | `make demo` |
| **Visual** | 3 | [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) | Flowise `v3.1.4` | Visual Low-Code + REST/SSE API: Tách Document Store (`documentStoreVS`) khỏi Chatflow, template JSON 1-click, `/vectorstore/query` | ~500–700 MB (1 container) | `make demo-offline` |
| **Workspace** | 4 | [anythingllm-rag-example](https://github.com/AJackTi/anythingllm-rag-example) | AnythingLLM `v1.21.0` | Private Workspace RAG: LanceDB tích hợp sẵn, `query` vs `chat` mode, Document Pinning, Threads cô lập | ~500–800 MB (1 container) | `make demo-offline` |
| **Streaming** | 5 | [pathway-rag-example](https://github.com/AJackTi/pathway-rag-example) | Pathway `v0.35.0` | Real-Time Streaming RAG: Tự động index tăng dần khi tạo/sửa/xóa file không cần restart, `/v1/statistics`, lọc glob | ~400–800 MB (native arm64 / 1 container) | `make demo-offline` |
| **Privacy** | 6 | [privategpt-rag-example](https://github.com/AJackTi/privategpt-rag-example) | PrivateGPT `v1.0.1` | Air-Gapped Zero-Egress Local RAG: `offline_mode: true`, cô lập multi-tenant collection Qdrant, `expand=true` window expansion | ~1–4 GB (kèm Ollama local) | `make demo-offline` |
| **Enterprise** | 7 | [dify-rag-example](https://github.com/AJackTi/dify-rag-example) | Dify `1.21.1` | Enterprise LLMOps Knowledge Pipeline: Tách 2 API key (Dataset vs App), async `indexing-status`, Hit Testing, DSL `0.7.0`, `retriever_resources` SSE | 0 MB (Cloud Sandbox) / ~4–6 GB (~15 container) | `make demo-offline` |
| **DeepDoc** | 8 | [ragflow](https://github.com/AJackTi/ragflow) | RAGFlow | Deep Document Understanding: PDF nhiều cột, bảng biểu tài chính, OCR layout & trích dẫn tọa độ trực quan | ~8–12 GB (stack nặng) | Docker upstream |
| **Production** | 9 | [production-rag-example](https://github.com/AJackTi/production-rag-example) | Pure Python + Ollama/OpenAI | Production Engineering: Reranking 2 tầng, Đánh giá 4 chỉ số kiểu RAGAS, Span Tracing (JSONL + Langfuse), Guardrails chống Direct & Indirect Prompt Injection (mức cơ bản bằng regex) | ~150 MB (API) / ~3 GB (Ollama) | `make demo` |

---

## 2. Cách chọn Framework RAG cho dự án thực tế

Xem phân tích chi tiết trong [docs/DECISION_MATRIX.md](docs/DECISION_MATRIX.md). Tóm tắt nhanh:
- **Backend Python cần kiểm soát sâu từng bước truy xuất:** **LangChain (#1)** cho pipeline tuyến tính; nâng lên **LangGraph (#2)** khi cần routing, tự viết lại câu hỏi (CRAG) hoặc kiểm tra ảo giác (Self-RAG).
- **Cần giao diện kéo-thả trực quan nhanh & gọi qua API:** **Flowise (#3)** (gọn 1 container) hoặc **Dify (#7)** (quản trị doanh nghiệp, phân tách 2 key, workflow DSL).
- **Cần Workspace nội bộ hỏi đáp tài liệu có sẵn UI, không muốn dựng thêm Vector DB:** **AnythingLLM (#4)** (LanceDB tích hợp sẵn, chế độ `query` chặt + ghim tài liệu).
- **Tài liệu thay đổi liên tục theo phút (giá cả, sự cố, feed vận hành):** **Pathway (#5)** (incremental streaming index, không bị cũ dữ liệu như batch).
- **Yêu cầu tuyệt đối không gửi dữ liệu ra Internet (dữ liệu y tế/tài chính nhạy cảm):** **PrivateGPT (#6)** (`offline_mode: true` + cô lập collection + mở rộng ngữ cảnh `expand=true`). Lưu ý: chạy offline **không đồng nghĩa** với tuân thủ HIPAA; bạn vẫn phải tự lo phân quyền, audit log, mã hóa và quy trình tổ chức.
- **Tài liệu PDF scan, bảng phức tạp nhiều trang:** **RAGFlow (#8)** (DeepDoc).
- **Đưa hệ thống lên Production thật:** Áp dụng 4 trụ cột ở **Production RAG (#9)** (Reranking + 4 chỉ số kiểu RAGAS + Tracing + Guardrails).

---

## 3. Kết quả Benchmark thực tế trên Mac M1 Pro (16 GB RAM, Ollama Metal GPU)

Đo trực tiếp trên **Apple M1 Pro 16 GB** với `ollama serve` (`127.0.0.1:11434`), **`nomic-embed-text` (274 MB)** và **`qwen2.5:3b` (1.9 GB)**:

### A. So sánh truy xuất trên `langchain-rag-example` (`fake-hash-128` vs `nomic-embed-text` thật)
| Chế độ | `fake` Hit@3 | `fake` MRR | Ollama `nomic-embed-text` Hit@3 | Ollama `nomic-embed-text` MRR | Nhận xét |
|---|---:|---:|---:|---:|---|
| `vector` | 7/8 (87.5%) | 0.875 | **8/8 (100.0%)** | **0.917** | Embedding thật tìm lại được `q01` (câu tra mã chính xác `ERR-4021`) mà bản giả lập `fake` bỏ sót. |
| `bm25` | 8/8 (100.0%) | 1.000 | **8/8 (100.0%)** | **1.000** | MRR cao nhất trên bộ này; mạnh với mã định danh chính xác (`ERR-4021`, `SVC-AUTH-02`). |
| `hybrid` (RRF) | 8/8 (100.0%) | 0.917 | **8/8 (100.0%)** | **0.938** | Nằm giữa hai chế độ kia; là điểm khởi đầu hợp lý cho truy vấn hỗn hợp, cần kiểm chứng trên dữ liệu của bạn. |

> **Lưu ý khi đọc bảng:** chỉ có 8 câu hỏi trả lời được trên 4 tài liệu. Một câu đã làm Hit@3 thay đổi 12,5 điểm phần trăm, nên bảng này minh họa cách đo chứ không chứng minh chế độ nào tốt hơn nói chung.

### B. Bốn bài học thực chiến rút ra khi chạy model 3B local (`qwen2.5:3b`)
1. **Linear RAG chạy rất mượt trên 3B:** Trả lời chính xác lỗi `ERR-4021` kèm citation `[incident_runbook#1]` và từ chối sạch câu hỏi ngoài tài liệu (`Refused: True`).
2. **Self-RAG + Fail-Closed cứu cánh khi model nhỏ quên citation:** Trên `langgraph-rag-example`, khi `qwen2.5:3b` thiếu `[chunk_id]`, `check_grounding` bắt lỗi ngay, thử sửa rồi từ chối an toàn thay vì trả câu chưa kiểm chứng.
3. **Model 3B cần prompt chấm điểm không neo số & reranker xác định:** Khi làm CRAG grader (`grade_documents`), `qwen2.5:3b` khá khắt khe; còn khi làm LLM-as-a-Judge, nếu đặt số mẫu `0.0` trong JSON template thì model 3B bị neo theo `0.0`. Sau khi bỏ số mẫu trong prompt ở `production-rag-example`, hiện tượng này hết: `--llm-judge` trên `qwen2.5:3b` chấm **Faithfulness 0.80 / Answer Relevancy 0.85**. Cùng lượt chạy, các chỉ số tính bằng code (judge không tham gia) là **Hit@1 1.00 / MRR 1.00 / Context Recall 0.9108**. Lưu ý judge chính là model đã sinh câu trả lời, và nếu lệnh gọi judge lỗi thì code âm thầm quay về cách đếm từ trùng. Trên production vẫn nên kết hợp **Cross-Encoder reranker** (`bge-reranker-v2-m3`) và một model judge riêng, mạnh hơn (7B+ hoặc cloud). *(Mặc định `--reranker cross-encoder` của repo dùng `ms-marco-MiniLM-L-6-v2`; đặt `RAG_CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3` để đổi.)*
4. **Phân rã độ trễ thực tế trên M1 Pro (`production-rag-example` SpanTracer, 12 trace Ollama thật):**
   - Toàn bộ 3 lớp Guardrails (`guardrail_input` + `guardrail_context` + `guardrail_output`): **~0.42 ms**
   - Stage-1 Hybrid Retrieve (`nomic-embed-text` + BM25 + RRF): **~47.7 ms trung bình**
   - Stage-2 Lexical Rerank (cửa sổ khoảng cách từ ngắn nhất): **~0.11 ms trung bình**
   - Stage-3 Generate (`qwen2.5:3b` Metal GPU): **~1.83 s trung bình** (`p50 1.47 s` / `p95 3.72 s`)

> **"Kiểu RAGAS" nghĩa là gì?** `production-rag-example` tự cài các phép đo xấp xỉ, không dùng thư viện `ragas`. Context Precision kiểm tra chunk có thuộc đúng file nguồn không; Context Recall đếm từ trùng với đáp án chuẩn; Faithfulness và Answer Relevancy cũng đếm từ trùng, trừ khi bật `--llm-judge` (chỉ với Ollama). Đừng so các số này với điểm của thư viện RAGAS chính thức.

---

## 4. Kế hoạch học 4 tuần (16 GB RAM thân thiện)

1. **Tuần 1 — Nền tảng & Agentic:** Hoàn thành **#1 LangChain** và **#2 LangGraph** (chạy `fake` trước rồi bật Ollama `qwen2.5:3b` + `nomic-embed-text`).
2. **Tuần 2 — Visual, Workspace & Streaming:** Trải nghiệm **#3 Flowise**, **#4 AnythingLLM**, **#5 Pathway** *(lưu ý trên Mac 16 GB chỉ bật 1 stack Docker mỗi lần — chạy `make down` trước khi `make up` repo khác)*.
3. **Tuần 3 — Bảo mật nội bộ & Doanh nghiệp:** Trải nghiệm **#6 PrivateGPT**, **#7 Dify** (Dify Cloud Sandbox miễn phí hoặc tự host Docker), và **#8 RAGFlow** cho PDF bảng phức tạp.
4. **Tuần 4 — Chuẩn hóa Production:** Chạy **#9 Production RAG**, thay bộ tài liệu thật của bạn vào `data/docs/`, so sánh Reranker trên 4 chỉ số kiểu RAGAS và theo dõi latency qua `make traces`.
