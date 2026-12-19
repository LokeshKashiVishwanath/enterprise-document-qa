"""Structure-aware ingestion, ACL enforcement, BM25 + semantic RRF retrieval.

Production: --backend chroma uses ChromaDB and a HuggingFace sentence-transformer.
Offline CI: --backend local uses deterministic hashed token embeddings; not a
substitute for production embeddings, but lets security and regression tests run.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
from fs_tools import read_file

ROOT = Path(__file__).resolve().parent
ROLES = {"intern", "employee", "hr", "engineering", "finance", "legal", "executive"}
TOKEN = re.compile(r"[a-z0-9]+")

def tokens(s): return TOKEN.findall(s.lower())

def embed_local(text: str, dim=384):
    """Offline deterministic feature hashing, NOT a learned embedding."""
    vec = np.zeros(dim, dtype=np.float32)
    for t in tokens(text):
        h = int(hashlib.sha256(t.encode()).hexdigest()[:12], 16)
        vec[h % dim] += 1 if (h // dim) % 2 else -1
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist() if norm else vec.tolist()

def split_sections(text: str, ext: str):
    """Heading-aware paragraphs; pipe-table rows kept as a single block.
    PDF and DOCX text is normalized to headings where a line ends in ':' or
    is a short title. This is a documented heuristic, not layout OCR.
    """
    blocks=[]; heading=[]; body=[]
    def flush():
        if body:
            blocks.append((" > ".join(heading) or "Overview", "\n".join(body).strip()))
            body.clear()
    for raw in text.splitlines():
        line=raw.strip()
        if not line: continue
        m=re.match(r"^(#{1,6})\s+(.+)$",line)
        is_heading=bool(m) or (line.endswith(':') and len(line)<90 and '|' not in line)
        if is_heading:
            flush()
            if m:
                depth=len(m.group(1)); heading=heading[:depth-1]+[m.group(2).strip()]
            else: heading=heading[:1]+[line[:-1].strip()] if heading else [line[:-1].strip()]
        else: body.append(line)
    flush()
    return blocks

def chunk_document(doc_id, text, ext):
    out=[]
    for path, body in split_sections(text,ext):
        if body:
            out.append({"chunk_id":f"{doc_id}:{len(out)+1}","heading_path":path,"text":body})
    return out

def allowed(meta, role):
    # Fail closed: missing/invalid ACL is never public.
    acl=meta.get('allowed_roles')
    return role in ROLES and isinstance(acl,list) and role in acl and all(r in ROLES for r in acl)

def load_documents(folder=ROOT/'documents'):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    chunks=[]
    for d in manifest['documents']:
        doc_id=d['doc_id']; f=(folder/d['path']).resolve()
        if not f.is_relative_to(folder.resolve()): raise ValueError('Path traversal in manifest')
        r=read_file(str(f))
        if not r['success']: raise RuntimeError(f"{doc_id}: {r['error']}")
        acl=d.get('allowed_roles',[]) # missing means no access
        if not isinstance(acl,list) or any(x not in ROLES for x in acl): acl=[]
        for c in chunk_document(doc_id,r['content'],f.suffix.lower()):
            c.update(doc_id=doc_id,title=d['title'],department=d['department'],allowed_roles=acl,source_path=d['path'])
            chunks.append(c)
    return chunks

def build_index(folder=ROOT/'documents', dest=ROOT/'index', backend='local', model='sentence-transformers/all-MiniLM-L6-v2'):
    chunks=load_documents(folder)
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    (dest/'chunks.json').write_text(json.dumps(chunks,indent=2),encoding='utf-8')
    if backend=='local':
        embeddings=np.array([embed_local(c['heading_path']+' '+c['text']) for c in chunks],dtype=np.float32)
        np.save(dest/'vectors.npy',embeddings)
    elif backend=='chroma':
        import chromadb
        from sentence_transformers import SentenceTransformer
        encoder=SentenceTransformer(model)
        vectors=encoder.encode([c['heading_path']+' '+c['text'] for c in chunks],normalize_embeddings=True).tolist()
        client=chromadb.PersistentClient(path=str(dest/'chroma'))
        try: client.delete_collection('company_chunks')
        except Exception: pass
        coll=client.create_collection('company_chunks',metadata={'hnsw:space':'cosine'})
        coll.add(ids=[c['chunk_id'] for c in chunks],embeddings=vectors,
                 documents=[c['text'] for c in chunks],
                 metadatas=[{'doc_id':c['doc_id'],'allowed_roles_csv':','.join(c['allowed_roles'])} for c in chunks])
    else: raise ValueError('backend must be local or chroma')
    (dest/'config.json').write_text(json.dumps({'backend':backend,'model':model}),encoding='utf-8')
    return len(chunks)

class Retriever:
    def __init__(self,index=ROOT/'index'):
        self.index=Path(index)
        self.chunks=json.loads((self.index/'chunks.json').read_text(encoding='utf-8'))
        self.config=json.loads((self.index/'config.json').read_text(encoding='utf-8'))
        if self.config['backend']=='local': self.vectors=np.load(self.index/'vectors.npy')
        else:
            import chromadb
            from sentence_transformers import SentenceTransformer
            self.encoder=SentenceTransformer(self.config['model'])
            self.coll=chromadb.PersistentClient(path=str(self.index/'chroma')).get_collection('company_chunks')
    def search(self,question,role,k=5,mode='hybrid'):
        if role not in ROLES: raise ValueError('Unknown role')
        # ACL FIRST: both BM25 and semantic rank only permitted chunks.
        eligible=[(i,c) for i,c in enumerate(self.chunks) if allowed(c,role)]
        if not eligible:return []
        terms=[tokens(c['heading_path']+' '+c['text']) for _,c in eligible]
        q=tokens(question)
        # BM25 implementation avoids an extra dependency for offline CI.
        N=len(terms); avg=sum(map(len,terms))/N or 1
        df=Counter(t for doc in terms for t in set(doc))
        bm=[]
        for doc in terms:
            tf=Counter(doc); score=0.
            for t in q:
                n=df[t]; idf=math.log(1+(N-n+.5)/(n+.5))
                score+=idf*tf[t]*2.2/(tf[t]+1.2*(.25+.75*len(doc)/avg)) if tf[t] else 0
            bm.append(score)
        if self.config['backend']=='local':
            v=np.array(embed_local(question)); sem=[float(self.vectors[i]@v) for i,_ in eligible]
        else:
            # Chroma query restricts candidate IDs before similarity search.
            ids=[c['chunk_id'] for _,c in eligible]
            vec=self.encoder.encode([question],normalize_embeddings=True)[0].tolist()
            # Query with eligible IDs as an ID whitelist; never query the entire collection.
            data=self.coll.get(ids=ids,include=['embeddings'])
            emap={cid:np.array(e) for cid,e in zip(data['ids'],data['embeddings'])}
            sem=[float(emap[c['chunk_id']]@np.array(vec)) for _,c in eligible]
        order_b=sorted(range(N),key=lambda j:(-bm[j],eligible[j][1]['chunk_id']))
        order_s=sorted(range(N),key=lambda j:(-sem[j],eligible[j][1]['chunk_id']))
        rb={j:r for r,j in enumerate(order_b,1)};rs={j:r for r,j in enumerate(order_s,1)}
        if mode=='keyword':order=order_b
        elif mode=='semantic':order=order_s
        elif mode=='hybrid':order=sorted(range(N),key=lambda j:(-(1/(60+rb[j])+1/(60+rs[j])),eligible[j][1]['chunk_id']))
        else:raise ValueError('Unknown search mode')
        # Exclude zero-evidence keyword results; semantic can retrieve paraphrases.
        result=[]
        for j in order:
            if mode=='keyword' and bm[j]<=0:continue
            c=eligible[j][1].copy()
            c.update(keyword_score=round(bm[j],5),semantic_score=round(sem[j],5),
                     rrf_score=round(1/(60+rb[j])+1/(60+rs[j]),7))
            result.append(c)
            if len(result)>=k:break
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['ingest','search']);p.add_argument('--backend',default='local',choices=['local','chroma']);p.add_argument('--question',default='meal limit');p.add_argument('--role',default='employee');a=p.parse_args()
    if a.command=='ingest':print('Indexed chunks:',build_index(backend=a.backend))
    else:print(json.dumps(Retriever().search(a.question,a.role),indent=2))
