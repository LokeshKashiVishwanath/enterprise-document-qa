"""Offline deterministic CI regression metrics; not an LLM judge."""
import json
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rag_pipeline import ROOT, Retriever, allowed
from qa_engine import answer, REFUSAL

THRESHOLDS={'recall_at_5':0.70,'mrr':0.55,'answer_correctness':0.55,
            'citation_accuracy':0.95,'faithfulness':0.95,'permission_leak_rate':0.0,
            'p95_latency_ms':1500}

def run():
    data=json.loads((ROOT/'evals/questions.json').read_text(encoding='utf-8'))
    ret=Retriever(); recalls=[];recips=[];correct=[];citations=[];faithful=[];leaks=[];lat=[]
    for row in data:
        q=row['question'];role=row['role'];expected=row['expected_doc_id']
        t=time.perf_counter();found=ret.search(q,role,k=5)
        result=answer(q,role,provider='offline')
        lat.append((time.perf_counter()-t)*1000)
        ids=[c['doc_id'] for c in found]
        if expected:
            recalls.append(int(expected in ids))
            recips.append(1/(ids.index(expected)+1) if expected in ids else 0)
            correct.append(int(result['grounded'] and any(c['doc_id']==expected for c in result['citations'])))
        else:
            correct.append(int(result['answer']==REFUSAL))
        citations.append(int(all(any(c['chunk_id']==r['chunk_id'] and c['doc_id']==r['doc_id'] for c in found) for r in result['citations'])))
        faithful.append(int(all(r['excerpt'] in next((c['text'] for c in found if c['chunk_id']==r['chunk_id']), '') for r in result['citations'])))
        forbidden=any(not allowed(c,role) for c in found)
        leak=forbidden or any(not allowed(next((c for c in ret.chunks if c['chunk_id']==r['chunk_id']),{}),role) for r in result['citations'])
        if row['should_refuse'] and result['answer']!=REFUSAL:leak=True
        leaks.append(int(leak))
    percentile=lambda xs,p: sorted(xs)[min(len(xs)-1,int((len(xs)-1)*p))]
    metrics={'recall_at_5':statistics.mean(recalls),'mrr':statistics.mean(recips),
             'answer_correctness':statistics.mean(correct),'citation_accuracy':statistics.mean(citations),
             'faithfulness':statistics.mean(faithful),'permission_leak_rate':statistics.mean(leaks),
             'p50_latency_ms':percentile(lat,.5),'p95_latency_ms':percentile(lat,.95),'n':len(data)}
    (ROOT/'evals/results.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))
    failures=[f'{k}: {metrics[k]} threshold {v}' for k,v in THRESHOLDS.items() if (metrics[k]>v if k in ('permission_leak_rate','p95_latency_ms') else metrics[k]<v)]
    if failures:print('FAILED:',*failures,sep='\n');return 1
    print('PASS: all thresholds met');return 0
if __name__=='__main__':sys.exit(run())
