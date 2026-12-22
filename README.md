# Offline Enterprise RAG Assistant

An on-premise, fully offline chatbot that answers employee questions from internal
documentation (wiki pages) and support tickets, with cited sources. Built as my
M.Sc. thesis project in Computer Science (AI), University of Padova, and developed
further into an internal tool.

> Portfolio copy: all company data, documents, credentials and internal
> configuration have been removed. All rights reserved; see [LICENSE](LICENSE).

## My role

I designed and built the system end to end: data export and cleaning, chunking and
embedding pipelines, hybrid retrieval, answer generation, the evaluation framework,
and the Docker-based deployment.

## What it does

- Ingests wiki documentation and support tickets, cleans them (signatures,
  disclaimers, quoted replies, wiki markup and tables) and splits them into chunks.
- Embeds the chunks with **multilingual-e5-large** and stores them in **Qdrant**;
  keyword search with **BM25** (SQLite FTS5) runs alongside vector search.
- **Hybrid retrieval** with RRF fusion and **CrossEncoder reranking**
  (bge-reranker-v2-m3), plus exact lookup for ticket numbers.
- Generates answers with a local LLM through **Ollama**, using only the retrieved
  context, with citations, and says "I don't know" when the documents don't
  support an answer.
- Works in **Italian and English**.
- Runs **fully offline on CPU**: no data leaves the company network.

### Retrieval details

- **LLM query planner** with deterministic checks: the LLM's guesses are only used
  after they are validated against retrieved documents.
- **Company resolution without a hard-coded list**: a company name must appear both
  in the user's question and in the retrieved documents.
- **Temporal queries** ("last 7 days", "most recent ticket") skip semantic search
  and use structured filter + sort.
- **Sibling-chunk expansion**, so a table split across chunks is retrieved whole.
- **Score gate** on raw dense scores to refuse when evidence is weak.

## Architecture

```mermaid
flowchart LR
    U[User] -->|HTTPS + basic auth| G[nginx gateway]
    G -->|/| UI[Streamlit UI]
    G -->|/api/| API[FastAPI API]
    UI --> API
    API --> Q[(Qdrant<br/>dense vectors)]
    API --> L[(SQLite FTS5<br/>BM25)]
    API --> O[Ollama<br/>LLM + query planner]
    API --> S[(SQLite<br/>chat state)]
```

All services run in Docker Compose on one host, fully offline. The API runs
retrieval (dense + BM25 with RRF fusion), CrossEncoder reranking, entity
recognition (GLiNER) and answer generation.

## Evaluation

The `scripts/eval/` folder contains the evaluation framework used in the thesis:

- **Retrieval benchmarks** against a hand-built gold set: Recall@k, MRR@10,
  comparing embedding models (e5-base, e5-large, bge-m3) and vector, BM25,
  routed and reranked variants.
- **Answer evaluation**: keyword correctness, citation grounding, and an LLM judge
  for faithfulness. "I don't know" answers are counted separately from wrong ones.
- **Refusal tests**: questions the system should *not* answer.
- **Systematic sweep** of 20 configurations (embedding model, LLM, score
  threshold, reranker depth), plus Italian language quality and determinism checks.
- Experiments on the public **WixQA** dataset, and latency probes.

## Tech stack

Python · FastAPI · Qdrant · Ollama · SQLite FTS5 · sentence-transformers ·
Streamlit · Docker Compose · nginx

## Running it

1. Copy `.env.example` to `.env` and adjust the values (model names, Qdrant
   collection). Documentation and ticket URLs are set in `docker-compose.yml`.
2. Put the models in `models/` (e.g. `intfloat/multilingual-e5-large`,
   `BAAI/bge-reranker-v2-m3`) and pull the LLM:
   `docker compose exec ollama ollama pull llama3.1:8b`
3. Create a self-signed certificate and a password file:
   ```bash
   openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
     -keyout nginx/certs/key.pem -out nginx/certs/cert.pem -subj "/CN=localhost"
   htpasswd -c nginx/htpasswd/.htpasswd demo
   ```
4. `docker compose up -d`
5. Load your own documents with the scripts in `scripts/`, then open
   `https://localhost`.

## License

All rights reserved. Shown for portfolio purposes only; see [LICENSE](LICENSE).
