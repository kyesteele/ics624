import os
import sys
import pickle
from tqdm import tqdm
from collections import defaultdict
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sparse_retrieval.BM25 import BM25
from sparse_retrieval.TFIDF import TFIDF
from dense_retrieval.DenseRetriever import DenseRetriever
from dense_retrieval.CrossEncoderReranker import CrossEncoderReranker
from hybrid_retrieval.Union import UnionFuser
from hybrid_retrieval.Intersection import IntersectionFuser
from hybrid_retrieval.WeightedSum import WeightedSumFuser
from metrics.Evaluator import Evaluator

DOC_LIMIT = 1000000
QUERY_LIMIT = 500
DENSE_MODELS = {
    "sbert": "sentence-transformers/paraphrase-TinyBERT-L6-v2",
    "colbert": "sentence-transformers/all-MiniLM-L6-v2",
    "knrm": "cross-encoder/ms-marco-TinyBERT-L-2-v2"
}

def load_data():
    ids, texts = [], []
    if not os.path.exists("dataset/collection.tsv"):
        print("Error: dataset/collection.tsv not found.")
        sys.exit(1)

    with open("dataset/collection.tsv", 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= DOC_LIMIT: break
            p = line.strip().split('\t', 1)
            if len(p) == 2:
                ids.append(p[0])
                texts.append(p[1])
    
    qrels = defaultdict(list)
    with open("dataset/qrels.train.tsv", 'r', encoding='utf-8') as f:
        for line in f:
            p = line.strip().split('\t')
            if len(p) >= 3:
                qrels[p[0]].append(p[2])
            
    queries = {}
    with open("dataset/queries/queries.train.tsv", 'r', encoding='utf-8') as f:
        for line in f:
            if len(queries) >= QUERY_LIMIT: break
            p = line.strip().split('\t')
            if len(p) == 2 and p[0] in qrels:
                queries[p[0]] = p[1]
            
    return ids, texts, queries, {qid: qrels[qid] for qid in queries}

def get_sparse_model(cls, texts, name):
    cache_path = f"cache_{name}_{DOC_LIMIT}.pkl"
    if os.path.exists(cache_path):
        print(f"Loading cached sparse model: {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    print(f"Computing sparse model: {name}...")
    model = cls(texts)
    with open(cache_path, 'wb') as f:
        pickle.dump(model, f)
    return model

def wrap_sparse(obj, query, ids, top_k=10):
    all_scores = []
    for i in range(len(ids)):
        score = obj.calculate_score(query, i)
        if score > 0:
            all_scores.append((ids[i], score))
    return sorted(all_scores, key=lambda x: x[1], reverse=True)[:top_k]

def main():
    ids, texts, queries, truths = load_data()
    docs_dict = dict(zip(ids, texts))
    tfidf = get_sparse_model(TFIDF, texts, "tfidf")
    bm25 = get_sparse_model(BM25, texts, "bm25")
    
    sbert_ip = DenseRetriever(DENSE_MODELS["sbert"], texts, ids, metric="IP")
    sbert_l2 = DenseRetriever(DENSE_MODELS["sbert"], texts, ids, metric="L2")
    colbert = DenseRetriever(DENSE_MODELS["colbert"], texts, ids, metric="IP")
    reranker = CrossEncoderReranker(DENSE_MODELS["knrm"])

    methods = {
        "TF-IDF": lambda q: [d for d, s in wrap_sparse(tfidf, q, ids)],
        "BM25": lambda q: [d for d, s in wrap_sparse(bm25, q, ids)],
        "S-BERT (IP)": lambda q: [d for d, s in sbert_ip.retrieve(q)],
        "S-BERT (L2)": lambda q: [d for d, s in sbert_l2.retrieve(q)],
        "ColBERT-style": lambda q: [d for d, s in colbert.retrieve(q)],
        "KNRM (Rerank BM25)": lambda q: [d for d, s in reranker.rerank(q, wrap_sparse(bm25, q, ids, 50), docs_dict)],
        "Hybrid-Intersection": lambda q: [d for d, s in IntersectionFuser.fuse(wrap_sparse(bm25, q, ids, 50), sbert_ip.retrieve(q, 50))],
        "Hybrid-Union": lambda q: [d for d, s in UnionFuser.fuse(wrap_sparse(bm25, q, ids, 50), sbert_ip.retrieve(q, 50))],
        "Hybrid-Weighted": lambda q: [d for d, s in WeightedSumFuser.fuse(wrap_sparse(bm25, q, ids, 50), sbert_ip.retrieve(q, 50))]
    }

    print(f"\n{'Method':25} | {'MRR':8} | {'Latency':8}")
    print("-" * 50)

    for name, func in methods.items():
        results = {}
        latencies = []
        
        for qid, qtext in tqdm(queries.items(), desc=f"Eval {name}", leave=False):
            res, l = Evaluator.measure_latency(func, qtext)
            results[qid] = res
            latencies.append(l)
        
        mrr = Evaluator.calculate_mrr(results, truths)
        avg_l = sum(latencies) / len(latencies)
        print(f"{name:25} | {mrr:.4f} | {avg_l:.4f}s")

if __name__ == "__main__":
    main()
