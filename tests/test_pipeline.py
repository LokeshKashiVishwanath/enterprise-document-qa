import json
from pathlib import Path
import pytest
from rag_pipeline import ROOT, build_index, Retriever, load_documents, allowed, split_sections
from qa_engine import answer, REFUSAL

@pytest.fixture(scope='session',autouse=True)
def index():build_index(backend='local')

def test_dataset():
    docs=json.loads((ROOT/'documents/manifest.json').read_text())['documents']
    assert len(docs)>=30 and len(set(d['department'] for d in docs))>=4
    assert {Path(d['path']).suffix for d in docs}>={'.pdf','.docx','.md','.txt'}

def test_chunk_heading():
    c=split_sections('# Policy\n## Meals\nMeals are $75.','.md')
    assert c[0][0]=='Policy > Meals'

def test_missing_acl_denied():
    assert not allowed({'allowed_roles':None},'executive')
    assert not allowed({},'intern')

def test_retrieval_acl(index):
    r=Retriever()
    for role in ['intern','employee','engineering','hr','legal']:
        assert all(c['department']!='finance' for c in r.search('Q3 revenue',role))
    assert any(c['doc_id']=='finance_q3_revenue' for c in r.search('Q3 revenue','finance'))

def test_answer_refusal(index):
    r=answer('What was Q3 revenue?','intern')
    assert r['answer']==REFUSAL and r['citations']==[] and not r['grounded']
    trace=json.loads((ROOT/'traces'/(r['trace_id']+'.json')).read_text())
    assert all(c['department']!='finance' for c in trace['retrieved_chunks'])

def test_trace(index):
    r=answer('What is the daily meal reimbursement limit when travelling?','employee')
    assert r['trace_id'].startswith('tr_')
    assert (ROOT/'traces'/(r['trace_id']+'.json')).exists()
