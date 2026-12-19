"""Cited, role-filtered QA with JSONL traces and optional OpenAI generation."""
import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path
from rag_pipeline import ROOT, Retriever, ROLES

REFUSAL="I don't have enough information to answer that."

def _evidence(question,chunks):
    """Conservative offline answer: only extract a sentence sharing a query term.
    This is NOT an LLM answer-quality substitute; used for CI safety tests.
    """
    stop={'what','which','when','where','who','how','does','the','is','are','was','were','in','for','of','a','an','to','and','about','company','policy'}
    terms=set(re.findall(r'[a-z0-9]+',question.lower()))-stop
    scored=[]
    for c in chunks:
        title_match=c['title'].lower() in question.lower()
        for sentence in re.split(r'(?<=[.!?])\s+|\n',c['text']):
            overlap=len(terms & set(re.findall(r'[a-z0-9]+',sentence.lower())))
            if title_match or overlap>=max(1,min(2,len(terms))):scored.append((overlap+100 if title_match else overlap,c,sentence.strip()))
    return max(scored,key=lambda x:x[0]) if scored else None

def answer(
    question,
    user_role,
    index=ROOT / "index",
    provider="offline",
    trace_dir=ROOT / "traces"
):
    # --------------------------------------------------
    # 1. Initialize tracing
    # --------------------------------------------------
    t0 = time.perf_counter()
    trace_id = "tr_" + uuid.uuid4().hex[:12]

    if user_role not in ROLES:
        raise ValueError("Invalid role")

    if provider not in ("offline", "openai"):
        raise ValueError("Unknown provider")

    t1 = time.perf_counter()

    # --------------------------------------------------
    # 2. Retrieve authorized document chunks
    # --------------------------------------------------
    chunks = Retriever(index).search(
        question,
        user_role,
        k=5
    )

    t2 = time.perf_counter()

    # --------------------------------------------------
    # 3. Prepare LLM prompt
    # --------------------------------------------------
    prompt = {
        "instruction": (
            "You are a company document question-answering assistant. "
            "Answer only using the supplied document snippets. "
            "Every factual sentence must include a citation such as [1]. "
            "Use only the citation numbers provided with the snippets. "
            "If the snippets do not support the answer, respond exactly: "
            "I don't have enough information to answer that. "
            "Never mention inaccessible or restricted documents."
        ),
        "question": question,
        "snippets": [
            {
                "ref": i + 1,
                "doc_id": c["doc_id"],
                "chunk_id": c["chunk_id"],
                "text": c["text"]
            }
            for i, c in enumerate(chunks)
        ]
    }

    citations = []
    text = REFUSAL

    # --------------------------------------------------
    # 4. Offline answer generation
    # --------------------------------------------------
    if provider == "offline":

        found = _evidence(question, chunks)

        if found:
            _, c, sentence = found

            ref = next(
                i
                for i, chunk in enumerate(chunks, 1)
                if chunk["chunk_id"] == c["chunk_id"]
            )

            text = sentence + f" [{ref}]"

            citations = [
                {
                    "ref": ref,
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "chunk_id": c["chunk_id"],
                    "excerpt": sentence
                }
            ]

    # --------------------------------------------------
    # 5. Real LLM generation using OpenRouter
    # --------------------------------------------------
    elif provider == "openai":

        # If nothing is authorized for retrieval,
        # do not send a request to the LLM.
        if chunks:

            from openai import (
                OpenAI,
                AuthenticationError,
                APIConnectionError,
                APIStatusError
            )

            # Read API key from environment
            api_key = os.getenv(
                "OPENROUTER_API_KEY", ""
            ).strip()

            if not api_key:
                raise ValueError(
                    "OPENROUTER_API_KEY is missing. "
                    "Configure it in your PowerShell terminal."
                )

            # Model configured at runtime
            model = os.getenv(
                "OPENAI_MODEL",
                "openai/gpt-4o-mini"
            )

            # Initialize OpenRouter client
            client = OpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                timeout=60.0,
                max_retries=2
            )

            try:

                # Send authorized context to the LLM
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": prompt["instruction"]
                        },
                        {
                            "role": "user",
                            "content": json.dumps({
                                "question": question,
                                "snippets": prompt["snippets"]
                            })
                        }
                    ],
                    temperature=0
                )

                raw = (
                    response.choices[0].message.content
                    or ""
                ).strip()

                # --------------------------------------
                # 6. Validate citations
                # --------------------------------------

                # Extract citation numbers
                refs = [
                    int(x)
                    for x in re.findall(
                        r"\[(\d+)\]",
                        raw
                    )
                ]

                # Verify citation numbers are valid
                valid_refs = (
                    bool(refs)
                    and all(
                        1 <= ref <= len(chunks)
                        for ref in refs
                    )
                )

                if valid_refs:

                    sentences = [
                        sentence.strip()
                        for sentence in re.split(
                            r"(?<=[.!?])\s+",
                            raw
                        )
                        if sentence.strip()
                    ]

                    # Each sentence must contain a citation
                    all_sentences_cited = all(
                        re.search(r"\[\d+\]", sentence)
                        for sentence in sentences
                    )

                    if all_sentences_cited:

                        text = raw

                        for ref in sorted(set(refs)):

                            chunk = chunks[ref - 1]

                            citations.append({
                                "ref": ref,
                                "doc_id": chunk["doc_id"],
                                "title": chunk["title"],
                                "chunk_id": chunk["chunk_id"],
                                "excerpt": chunk["text"][:240]
                            })

                # If citations are invalid, retain REFUSAL.

            except AuthenticationError as exc:
                raise RuntimeError(
                    "OpenRouter authentication failed. "
                    "Check your API key and whether the "
                    "Authorization header reaches OpenRouter."
                ) from exc

            except APIConnectionError as exc:
                raise RuntimeError(
                    "Unable to connect to OpenRouter. "
                    "Check your internet connection or proxy."
                ) from exc

            except APIStatusError as exc:
                raise RuntimeError(
                    f"OpenRouter API returned HTTP "
                    f"{exc.status_code}."
                ) from exc

    # --------------------------------------------------
    # 7. Build final JSON response
    # --------------------------------------------------
    t3 = time.perf_counter()

    result = {
        "question": question,
        "user_role": user_role,
        "answer": text,
        "citations": citations,
        "grounded": bool(citations),
        "trace_id": trace_id
    }

    # --------------------------------------------------
    # 8. Build execution trace
    # --------------------------------------------------
    trace = {
        "trace_id": trace_id,
        "question": question,
        "user_role": user_role,

        "access_filter": {
            "allowed_roles_contains": user_role,
            "default_deny": True
        },

        "retrieved_chunks": chunks,

        "prompt": prompt,

        "result": result,

        "latency_ms": {
            "setup": round((t1 - t0) * 1000, 2),
            "retrieval": round((t2 - t1) * 1000, 2),
            "generation": round((t3 - t2) * 1000, 2),
            "total": round((t3 - t0) * 1000, 2)
        }
    }

    # --------------------------------------------------
    # 9. Save trace to file
    # --------------------------------------------------
    trace_dir = Path(trace_dir)

    trace_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    trace_path = trace_dir / f"{trace_id}.json"

    trace_path.write_text(
        json.dumps(trace, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # 10. Return final response
    # --------------------------------------------------
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('question');p.add_argument('--role',default='employee');p.add_argument('--provider',choices=['offline','openai'],default='offline');a=p.parse_args()
    print(json.dumps(answer(a.question,a.role,provider=a.provider),indent=2))
