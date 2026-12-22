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
  disclaimers, quoted replies) and splits them into chunks.
- Embeds the chunks and stores them in **Qdrant**; keyword search with **BM25**
  (SQLite FTS) runs alongside vector search.
- **Hybrid retrieval** with fusion and reranking, plus exact lookup for ticket numbers.
- Generates answers with a local LLM through **Ollama**, using only the retrieved
  context, with citations, and says "I don't know" when the documents don't
  support an answer.
- Works in **Italian and English**.
- Runs **fully offline on CPU**: no data leaves the company network.

## Architecture

```mermaid
flowchart LR
    wiki[(Wiki docs)] --> ingest
    tickets[(Support tickets)] --> ingest
    ingest[Ingestion scripts<br/>export, clean, chunk, embed] --> qdrant
    ingest --> fts
    user([User]) --> nginx[nginx<br/>basic auth, TLS]
    nginx -->|/| ui[Streamlit UI]
    nginx -->|/api/| lb[API load balancer<br/>nginx, least_conn]
    ui --> lb
    lb --> api1[FastAPI instance 1]
    lb --> api2[FastAPI instance 2]
    api1 --> retr[Hybrid retrieval<br/>vector + BM25 + rerank]
    api2 --> retr
    retr --> qdrant[(Qdrant)]
    retr --> fts[(SQLite FTS / BM25)]
    api1 --> llm[Ollama<br/>local LLM]
    api2 --> llm
```

## Evaluation

The `scripts/eval/` folder contains the evaluation framework used in the thesis:
- **Retrieval benchmarks** against a hand-built gold set (vector, BM25, routed and
  reranked variants).
- **Answer evaluation** with an LLM judge (faithfulness, use of sources, refusal
  when the answer is not in the context).
- Experiments on the public **WixQA** dataset, and latency probes.

## Tech stack

Python · FastAPI · Qdrant · Ollama · SQLite FTS5 · Streamlit · Docker Compose · nginx

## Running it

1. Copy `docker-compose.yml`, set your own values for the environment variables
   (documentation and ticket URLs, model names).
2. Create a TLS certificate and an nginx password file for the demo
   (`htpasswd -c nginx/htpasswd/.htpasswd demo`).
3. `docker compose up -d`
4. Load your own documents with the scripts in `scripts/`, then open the UI.

## License

All rights reserved. Shown for portfolio purposes only; see [LICENSE](LICENSE).
