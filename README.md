# Context Engineering for Sales Agents: A Visual Knowledge Base and a Staged "Brain" for Automated First-Line Customer Communication

**Authors :** Alan Abzalkhanuly, Aklima, Bekdaulet, Zhanerke Madalieva
**Affiliation:** Onswer (formerly Weave), Almaty, Kazakhstan; Kazakh-British Technical University
**Status:** technical report

---

## Abstract

Small and medium-sized businesses lose qualified leads because incoming messages are answered late, inconsistently, or never. Prior work in *Harvard Business Review* (Oldroyd, McElheran and Elkington, 2011) showed that response speed is a strong determinant of lead qualification, and that most firms respond slowly or not at all. We describe Onswer (formerly Weave), a B2B SaaS platform that automates first-line sales communication over WhatsApp and Telegram and synchronises results with AmoCRM and Bitrix24. We focus on the two components that give an LLM agent its usefulness: (1) the **context layer**, a visual retrieval-augmented knowledge base that indexes documents as page images and retrieves them with a two-stage dense + late-interaction search; and (2) the **brain**, a staged conversation engine with intent detection, tool calling, message batching, queue-based scaling, follow-ups and CRM extraction. We describe the design decisions and trade-offs, define an evaluation protocol based on production logs, and discuss limitations. This report describes the system; it does not yet contain a controlled evaluation of the system against human sales teams.

## 1. Introduction

A customer who writes to a business on a messenger expects an answer within minutes. Small businesses typically cannot staff a channel around the clock, so replies arrive late, and some messages never reach the CRM funnel. The problem is operational rather than informational: the answer often exists in a price list or catalogue, but nobody is available to find it and send it at the right moment.

Large language models make an automatic first response feasible, but a bare model is not a sales agent. It does not know the company's prices, it does not know where the customer is in the sales process, it cannot act (book a meeting, create a deal), and it cannot be run reliably at scale against messenger APIs. We therefore treat the problem as one of *context engineering*: giving the model the right knowledge (the knowledge base), the right state and behaviour (the brain), and the right infrastructure to run continuously.

Contributions:

1. A visual knowledge base that indexes PDF pages as images, preserving tables and layout that text-only pipelines lose, with multi-tenant isolation (Section 4).
2. A staged conversation engine that combines a sales-funnel state machine, intent detection, tool calling, robust parsing of model output and human-like message handling (Section 5).
3. An evaluation protocol and measurement tooling based on production logs, to compare response behaviour against published baselines (Section 6).

## 2. Background and baseline

The motivating baseline is the study "The Short Life of Online Sales Leads" by Oldroyd, McElheran and Elkington (*Harvard Business Review*, March 2011). As reported in secondary sources, the authors audited 2,241 US companies using test web leads and found that a minority replied within an hour, a substantial share never replied, and the average response time among those that did reply was about 42 hours. The same line of work is widely cited for the finding that companies contacting a lead within an hour were roughly seven times as likely to qualify it as those that waited an hour longer, and far more likely than those that waited a day.

> **Verification note for the authors:** the full *HBR* article is paywalled and the figures above were taken from secondary summaries. Before publishing, read the original at https://hbr.org/2011/03/the-short-life-of-online-sales-leads and replace the paraphrase with exact figures and quotations (each under 15 words).

The study concerns US companies in 2011 and web-form leads, not messenger conversations in Kazakhstan and the CIS. We use it as a motivating benchmark for *speed*, not as a claim about our market.

### 2.1 Visual document retrieval

Our knowledge base follows the *vision-space* retrieval idea introduced by ColPali (Faysse et al., ICLR 2025): instead of parsing a PDF into text chunks (layout detection, OCR, optional captioning), embed the **image of each page** with a vision-language model into ColBERT-style multi-vector representations and score queries with late interaction (MaxSim). This is document retrieval over page images, **not video retrieval**. The authors also release ViDoRe, a page-level benchmark. Relevant reported results (nDCG@5, averaged over the ViDoRe tasks, Table 2 of the paper):

| System | Average nDCG@5 |
|---|---|
| Text pipeline + OCR, BM25 | 65.5 |
| Text pipeline + captioning, BGE-M3 | 67.0 |
| ColPali (late interaction over page images) | 81.3 |
| ColQwen2-VL variant, 768 patches (their ablation, Table 7) | 86.6 |

The same paper reports indexing at about 0.39 s per page for ColPali versus about 7.22 s per page for a parsing pipeline with OCR and captioning (NVIDIA L4 GPU), a storage footprint of about 257.5 KB per page in float16, and that token pooling with a factor of 3 removes about two thirds of stored vectors while keeping about 97.8% of performance. These numbers come from ViDoRe's mostly English academic and public-document tasks; they are evidence for the approach, not a measurement of our own corpus of price lists and catalogues, which we evaluate separately in Section 6.

Subsequent work extends vision-based RAG with iterative, reinforcement-learned perception and reasoning (VRAG-RL, Wang et al., 2025). Our system uses a single retrieval step followed by generation and does not include such iterative reasoning.

## 3. System overview

Onswer is a monorepo of four cooperating applications:

| Component | Stack | Role |
|---|---|---|
| `weave-express` | Node.js, Express 5, TypeScript, Mongoose, BullMQ | Public REST API, JWT auth, conversation engine, channel adapters, CRM sync, three queue workers |
| `weave-fastapi` | Python, FastAPI, PyTorch | Visual RAG: indexing and search |
| `weave-front` | Next.js 16, React 19, Tailwind 4 | Customer dashboard and built-in CRM |
| `weave-admin` | Next.js | Platform administration |

Data stores: MongoDB Atlas (users, agents, chats, history, CRM entities), Redis (cache and BullMQ queues), Qdrant (vectors) and Cloudflare R2 (page images, media). Channels: WhatsApp (through a headless-browser session library) and the Telegram Bot API. CRM: AmoCRM and Bitrix24 over OAuth 2.0.

The system is split along workload lines: the message path (many short, event-driven jobs) runs on Node.js, and the ML path (PDF rendering, embedding and re-ranking on PyTorch models) runs on Python.

## 4. The context layer: a visual knowledge base

### 4.1 Motivation

Text-only RAG converts documents to text chunks. For price lists, catalogues and presentations this discards exactly what matters: tables, column alignment, charts and layout. We index each **page as an image** instead and pass retrieved page images to a multimodal model.

### 4.2 Indexing

1. The uploaded PDF (limit 50 MB) is rendered to one image per page.
2. Each page image is stored in object storage under `knowledge/{agent_id}/{doc_id}/page_n.jpg`.
3. Each page receives two vectors: a **dense** vector (1024 dimensions, cosine) from a CLIP-style text-image encoder, and a **multivector** (128 dimensions per patch, binary-quantised, MaxSim comparator) from a late-interaction visual document retriever of the ColPali family.
4. Both vectors and a payload (including `agent_id`) are written to a single Qdrant point.

### 4.3 Retrieval

Search is two-stage. Stage one prefetches `3 × top_k` candidates with the cheap dense vector, filtered by `agent_id`. Stage two re-ranks those candidates with the late-interaction multivector using MaxSim and keeps `top_k`. This trades a small amount of extra work for higher precision than dense search alone, at lower cost than running late interaction over the whole collection.

If response generation is requested, the top pages are passed as image URLs to a multimodal LLM together with the question and an instruction to answer only from the pages.

### 4.4 Multi-tenancy and key handling

Every query is filtered by `agent_id` through a payload index, which isolates each customer's documents inside one collection. The FastAPI service is stateless with respect to users: the Express API passes a user-context header (agent id, provider, model, per-agent API keys), and FastAPI does not store the keys. Each customer therefore brings their own LLM key, and cost is attributable per agent.

### 4.5 Trade-offs

The visual pipeline needs heavier hardware (the models load into memory at start-up, with GPU or large RAM preferred), costs more per page to index than text chunking, and adds a network hop between services. We accepted these costs because pricing documents are table- and layout-dominated.

## 5. The brain: a staged conversation engine

### 5.1 Intake and flow control

Messages from WhatsApp and Telegram are not processed inline. They are enqueued in Redis (BullMQ) and consumed by workers with a concurrency of five conversations per worker process. This separates message reception from LLM latency, supports retries on model failure, and allows workers to be scaled independently of the API. Two further workers send delayed **follow-up** messages to customers who stop replying and **auto-resume** abandoned dialogues.

Before generation the engine de-duplicates by message id (messenger webhooks can fire twice), applies Redis-based throttling, and checks the customer's subscription message quota.

### 5.2 Human-like message handling

Customers often write in fragments ("Hi", "How much?", "When can we start?"). The engine groups messages that arrive within a ten-second window (up to ten messages, at most twenty seconds of waiting) and answers them as one turn. Replies are delayed by a typing-time estimate plus a random delay of roughly 0.7 to 1.3 seconds. Voice messages are transcribed before processing. These choices deliberately trade a few seconds of latency for naturalness; they matter for the evaluation in Section 6.

### 5.3 State and intent

Each chat keeps a conversation state: stage, last detected intent, turn count, history and the agent's configuration. The sales funnel is an explicit state machine: `intro → qualification → solution → objection handling → closing → complete`, with `follow_up` as a side state. The model returns its proposed `next_stage` on every turn. A lightweight detector classifies customer intent (greeting, pricing, features, timeline, price objection, trust objection, decision maker, handoff, closing, unknown, empty).

### 5.4 Generation and robust parsing

The model is asked for structured JSON containing the messages to send and the next stage. Real model output is messy, so the parser extracts JSON from fenced or bare text, repairs common errors (trailing commas, missing brackets), supports intentional silence (an empty message list), and falls back to splitting plain text by lines. Hidden CRM fields are carried in an inline tag that is extracted before JSON parsing so that it cannot break the structure.

### 5.5 Actions

Agents can be given custom functions (for example book a meeting, create a deal, check a schedule). The model requests a call; the engine fills system-resolved parameters (chat id, agent id, current time in the agent's time zone), executes the function, appends the result to the context and generates again. Extracted contact and deal data is synchronised to AmoCRM or Bitrix24 and mirrored in a built-in CRM.

### 5.6 Providers, cost and limits

A provider abstraction supports OpenAI and Google models with a fallback on failure. Per-agent settings select provider, model, temperature and token limits. Every call records prompt and completion tokens and cost, which feed per-agent analytics and subscription limits.

### 5.7 Known weaknesses

The central conversation service is a very large class and is hard to test in isolation. Conversation state is held in memory with eviction of idle chats, so state is lost on restart. The WhatsApp library drives one headless browser per session (about 200 MB each), which is fragile and limits density. MongoDB has no migration framework. These are accepted MVP trade-offs.

## 6. Evaluation protocol

We do not claim a controlled comparison. The system logs every message with timestamps, so we define the following metrics, computed over production conversations by `scripts/response_latency.py`:

| Metric | Definition |
|---|---|
| First-response latency | Time from the first customer message in a chat to the first assistant message |
| Responded within 5 min / 1 h | Share of chats whose first-response latency is below the threshold |
| Never answered | Share of chats with no assistant message |
| Funnel progress | Share of chats reaching each stage (qualification, solution, closing) |
| Follow-up recovery | Share of chats that receive a customer reply after a follow-up |

**Comparison with the baseline.** The published baseline reports response times measured in hours and a large share of unanswered leads. Our design bounds first-response latency by the batching window (about 10 s, at most 20 s) plus model time and typing delay, so we expect latency in the order of seconds to tens of seconds and a near-zero unanswered share, except when a quota is exhausted or a channel session is disconnected. This is a design expectation, and Table 1 must be filled with measured values before any such claim is published.

**Table 1. Measured results (to be completed from logs)**

| Metric | Value | n (chats) | Period |
|---|---|---|---|
| Median first-response latency | _TBD_ | _TBD_ | _TBD_ |
| 95th-percentile latency | _TBD_ | _TBD_ | _TBD_ |
| Responded within 5 minutes | _TBD_ | _TBD_ | _TBD_ |
| Never answered | _TBD_ | _TBD_ | _TBD_ |

**Planned retrieval experiment.** To justify the visual pipeline we will compare it with a text-chunk pipeline on a set of real pricing PDFs: for a fixed question set, measure whether the correct page is in the top-k, and have a reviewer grade answer correctness. Reporting both accuracy and per-page indexing cost would turn the design argument in Section 4.1 into evidence.

## 7. Limitations

- No controlled comparison against human sales staff and no measured conversion data in this draft.
- The baseline is a 2011 US study of web leads, not messenger conversations in our market.
- Latency is deliberately increased by batching and typing delay; a fast first token is not the goal.
- Customer data is processed by third-party LLM providers; deployments must account for data-protection requirements.
- WhatsApp access through an unofficial library may violate platform terms and can be disrupted; an official business API is a more durable option.

## 8. Conclusion

We presented the design of an LLM sales agent organised around two components: a visual knowledge base that keeps document layout and a staged conversation engine that holds state, takes actions and runs reliably on queues. The next step is to measure first-response latency and funnel progress on production logs and to run the retrieval comparison, which will turn the design claims into evidence.

## References

1. J. B. Oldroyd, K. McElheran, D. Elkington. "The Short Life of Online Sales Leads." *Harvard Business Review* 89(3), March 2011. https://hbr.org/2011/03/the-short-life-of-online-sales-leads
2. M. Faysse, H. Sibille, T. Wu, B. Omrani, G. Viaud, C. Hudelot, P. Colombo. "ColPali: Efficient Document Retrieval with Vision Language Models." ICLR 2025. arXiv:2407.01449. Models, data and ViDoRe benchmark: https://huggingface.co/vidore
2a. Q. Wang, R. Ding, Y. Zeng, Z. Chen, L. Chen, S. Wang, P. Xie, F. Huang, F. Zhao. "VRAG-RL: Empower Vision-Perception-Based RAG for Visually Rich Information Understanding via Iterative Reasoning with Reinforcement Learning." arXiv:2505.22019, 2025.
3. Jina AI. "jina-clip-v2" multilingual multimodal embeddings. (dense encoder)
4. Qdrant documentation: multivector search, quantisation and payload filtering.
5. BullMQ documentation: Redis-based job queues.

> Before publishing, check items 3 to 5 against the official sources and add the exact titles, authors and links you used. Items 2 and 2a were checked against the paper text and the arXiv abstract page. Confirm which exact checkpoint you run (`vidore/colqwen2-v1.0`): the 86.6 figure above is for the ColQwen2-VL variant in the ColPali paper's ablation and may not equal that released checkpoint's score on ViDoRe.
