# PRD — RAG PDF Chatbot

> **Mục tiêu học tập:** Nắm vững LangChain, RAG pipeline, LLMOps thực tế thông qua việc build sản phẩm hoàn chỉnh có thể demo được.

---

## 1. Overview

| | |
|---|---|
| **Project name** | DocChat — PDF Question Answering Chatbot |
| **Thời gian** | 4 tuần (4–7h/tuần) |
| **Người thực hiện** | Solo developer |
| **Mục tiêu chính** | Build, deploy và demo được RAG app thực tế lên portfolio |

---

## 2. Problem Statement

Developer đang làm việc với nhiều tài liệu kỹ thuật (spec, API doc, báo cáo...) nhưng phải đọc thủ công để tìm thông tin. Cần một công cụ cho phép hỏi đáp tự nhiên với nội dung tài liệu mà không cần đọc toàn bộ.

---

## 3. Goals

### Must Have (MVP)
- [ ] Upload file PDF và xử lý thành công
- [ ] Trả lời câu hỏi dựa trên nội dung PDF (không hallucinate ngoài tài liệu)
- [ ] Hiển thị nguồn trích dẫn (trang số, đoạn văn) kèm theo câu trả lời
- [ ] Giao diện chat đơn giản, chạy được trên browser
- [ ] Deploy public, có link demo

### Should Have
- [ ] Chat history — nhớ context trong cùng 1 session
- [ ] Xử lý được nhiều file PDF cùng lúc
- [ ] Hiển thị confidence / relevance score của kết quả

### Won't Have (scope này)
- Xác thực người dùng (login/auth)
- Lưu trữ lịch sử chat giữa các session
- Hỗ trợ file Word, Excel

---

## 4. User Stories

```
US-01: Là người dùng, tôi muốn upload file PDF để chatbot có thể đọc nội dung.
US-02: Là người dùng, tôi muốn gõ câu hỏi bằng tiếng Việt hoặc tiếng Anh và nhận câu trả lời liên quan.
US-03: Là người dùng, tôi muốn biết câu trả lời được lấy từ trang nào trong PDF.
US-04: Là người dùng, tôi muốn tiếp tục hỏi follow-up mà bot vẫn nhớ context trước đó.
US-05: Là người dùng, tôi muốn bot nói "Tôi không tìm thấy thông tin này trong tài liệu" thay vì bịa ra câu trả lời.
```

---

## 5. Tech Stack

### Core
| Layer | Technology | Lý do chọn |
|-------|-----------|------------|
| **LLM** | OpenAI GPT-4o-mini | Rẻ, đủ mạnh cho Q&A, dễ swap sang Gemini sau |
| **Orchestration** | LangChain v0.2+ | Mục tiêu học tập chính của project |
| **Embedding** | OpenAI `text-embedding-3-small` | Nhanh, rẻ, chất lượng tốt |
| **Vector DB** | ChromaDB (local) | Không cần setup server, phù hợp MVP |
| **Document Loader** | LangChain `PyPDFLoader` | Tích hợp sẵn trong LangChain |
| **UI** | Streamlit | Build UI nhanh, không cần frontend skill |
| **Tracing / LLMOps** | LangSmith (free tier) | Debug chain, monitor latency, trace calls |
| **Language** | Python 3.11+ | Standard cho AI stack |

### Infrastructure
| | |
|---|---|
| **Local dev** | VS Code + virtualenv |
| **Deploy** | Hugging Face Spaces (free) |
| **Version control** | GitHub |
| **Secrets management** | `.env` local, HF Spaces secrets khi deploy |

---

## 6. System Architecture

```
┌─────────────┐     Upload PDF      ┌──────────────────┐
│    User     │ ──────────────────► │   Streamlit UI   │
│  (Browser)  │ ◄────────────────── │                  │
└─────────────┘    Chat response    └────────┬─────────┘
                                             │
                                             ▼
                                   ┌──────────────────┐
                                   │  LangChain Chain  │
                                   │                  │
                                   │  1. Load PDF     │
                                   │  2. Chunk text   │
                                   │  3. Embed        │
                                   │  4. Retrieve     │
                                   │  5. Augment      │
                                   │  6. Generate     │
                                   └──┬───────────┬───┘
                                      │           │
                              ┌───────▼──┐   ┌────▼──────┐
                              │ ChromaDB │   │ OpenAI API│
                              │(Vector   │   │(LLM +     │
                              │ Store)   │   │ Embedding)│
                              └──────────┘   └───────────┘
                                      │
                              ┌───────▼──────┐
                              │  LangSmith   │
                              │  (Tracing)   │
                              └──────────────┘
```

---

## 7. RAG Pipeline Design

### 7.1 Indexing Pipeline (chạy 1 lần khi upload)

```
PDF File
  └─► PyPDFLoader          # Đọc file, giữ metadata (page number)
        └─► RecursiveCharacterTextSplitter
              chunk_size = 1000
              chunk_overlap = 200   # Quan trọng: tránh mất context ở boundary
              └─► OpenAIEmbeddings (text-embedding-3-small)
                    └─► ChromaDB.add_documents()
```

### 7.2 Query Pipeline (mỗi lần user hỏi)

```
User Question
  └─► OpenAIEmbeddings     # Embed câu hỏi
        └─► ChromaDB.similarity_search(k=4)   # Lấy 4 chunks liên quan nhất
              └─► PromptTemplate              # Kết hợp context + question
                    └─► ChatOpenAI (gpt-4o-mini)
                          └─► Response + Source Documents
```

### 7.3 Prompt Template

```
System: Bạn là trợ lý phân tích tài liệu. Chỉ trả lời dựa trên context được cung cấp.
Nếu không tìm thấy thông tin trong context, hãy nói rõ "Tôi không tìm thấy thông tin này trong tài liệu."
Không được suy đoán hoặc thêm thông tin ngoài tài liệu.

Context: {context}

Chat History: {chat_history}

Question: {question}

Answer:
```

---

## 8. Cấu trúc thư mục

```
docchat/
├── app.py                  # Streamlit UI entry point
├── rag/
│   ├── __init__.py
│   ├── loader.py           # PDF loading & chunking
│   ├── embedder.py         # Embedding + ChromaDB
│   ├── chain.py            # LangChain chain assembly
│   └── prompts.py          # Prompt templates
├── utils/
│   └── helpers.py          # Format sources, clean text
├── .env.example            # Template cho API keys
├── requirements.txt
└── README.md               # Hướng dẫn chạy + link demo
```

---

## 9. Kế hoạch 4 tuần

### Tuần 1 — RAG Pipeline Core
- [ ] Setup project structure, virtualenv, `.env`
- [ ] Kết nối LangSmith để trace từ đầu
- [ ] Implement `loader.py`: load PDF → chunk → embed → lưu ChromaDB
- [ ] Test retrieval: query thủ công và kiểm tra chunk trả về có đúng không
- [ ] **Checkpoint:** Retriever trả về đúng đoạn văn khi query

### Tuần 2 — LangChain Chain + Chat History
- [ ] Implement `chain.py` với `ConversationalRetrievalChain`
- [ ] Thêm `ConversationBufferWindowMemory` (giữ 5 turn gần nhất)
- [ ] Test end-to-end: hỏi → nhận câu trả lời + source documents
- [ ] Xem LangSmith trace, hiểu từng bước chain chạy
- [ ] **Checkpoint:** Chain trả lời đúng, kèm page number nguồn

### Tuần 3 — Streamlit UI
- [ ] Build UI: file uploader, chat interface, hiển thị sources
- [ ] Handle edge cases: file quá lớn, câu hỏi không liên quan
- [ ] Thêm loading spinner, error messages rõ ràng
- [ ] **Checkpoint:** App chạy local hoàn chỉnh, demo được

### Tuần 4 — Deploy + Polish
- [ ] Deploy lên Hugging Face Spaces
- [ ] Viết `README.md` đẹp: architecture diagram, cách chạy, screenshot
- [ ] Đo và ghi lại: latency trung bình, token cost ước tính
- [ ] **Checkpoint:** Public link hoạt động, sẵn sàng share

---

## 10. Định nghĩa "Done"

Project được coi là hoàn thành khi:

1. ✅ Public link trên Hugging Face Spaces hoạt động
2. ✅ GitHub repo có README đầy đủ + architecture diagram
3. ✅ Có thể giải thích từng bước RAG pipeline trong interview không cần nhìn code
4. ✅ LangSmith dashboard có trace của ít nhất 20 real queries
5. ✅ Bot trả lời "không tìm thấy" thay vì hallucinate khi hỏi ngoài tài liệu

---

## 11. Rủi ro & Mitigation

| Rủi ro | Khả năng | Mitigation |
|--------|----------|------------|
| PDF có scan/image, không đọc được text | Trung bình | Dùng `pypdf` trước, fallback `pdfplumber` |
| OpenAI API cost vượt budget | Thấp | Dùng `gpt-4o-mini`, đặt max_tokens=500 |
| ChromaDB conflict version với LangChain | Cao | Pin version trong `requirements.txt` từ đầu |
| Deploy HF Spaces bị timeout với PDF lớn | Trung bình | Giới hạn file size 10MB trong UI |

---

*Tài liệu này được tạo ngày 17/03/2026 — cập nhật khi có thay đổi scope.*
