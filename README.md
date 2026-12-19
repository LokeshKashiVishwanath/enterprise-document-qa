# Permission-aware hybrid RAG: end-to-end assignment



## Architecture
1. `fs_tools.read_file` extracts PDF, DOCX, TXT, Markdown.
2. `rag_pipeline.py` splits by headings, preserves heading paths, attaches doc/chunk IDs and ACLs. Missing ACL means no access.
3. Indexing offers **real HuggingFace sentence embeddings + ChromaDB** (`--backend chroma`) or **offline deterministic hashed vectors
4. Retrieval first filters chunks by role, computes BM25 and semantic cosine scores **only over authorized chunks**, fuses ranks with RRF (constant 60), returns top 5.
5. `qa_engine.py` produces cited JSON and a trace file. Offline mode extracts supported sentences; OpenAI mode generates text and checks citation syntax. Unsupported requests should refuse.
6. `evals/run_evals.py` gates CI on retrieval, citation, faithfulness, permission, correctness and latency.

## Windows / VS Code setup
Open this folder in VS Code PowerShell. If your Python installation is elsewhere, replace `py -3.11` with the full path to `python.exe`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ci.txt
python rag_pipeline.py ingest --backend local
python qa_engine.py "What does the Travel and Expense Policy say about meals?" --role employee
python qa_engine.py "What was Q3 revenue?" --role intern
python -m pytest -q
python evals/run_evals.py
```

For the **real learned-embedding/vector-DB** path:

```powershell
python -m pip install -r requirements.txt
python rag_pipeline.py ingest --backend chroma
python qa_engine.py "What does the Travel and Expense Policy say about meals?" --role employee --provider openai
```

Set `OPENAI_API_KEY` in your shell before OpenAI mode. Do not commit keys or send real confidential documents to an unapproved model provider. The HuggingFace model is downloaded on first run. Chroma and embeddings are stored in `index/` (ignored by Git).

## Data model
Each manifest entry declares `doc_id`, `title`, `department`, `path`, `allowed_roles`. Each chunk carries those fields plus `chunk_id`, `heading_path`, `text`. Missing/invalid access rules default to `[]` (deny all). Roles: intern, employee, hr, engineering, finance, legal, executive. This is a demo ACL policy, not an enterprise IAM integration.

## Eval suite
30 questions: 24 expected-source questions, three finance permission traps and three unknown questions. Metrics are written to `evals/results.json` and checked against thresholds in `evals/run_evals.py`. Any leak fails CI. The offline answer correctness metric is a **source-ID proxy**, not a semantic judge; faithfulness checks whether cited excerpts occur in retrieved chunks. Real-world deployment needs human review and an independent LLM judge with a verified gold answer set.



