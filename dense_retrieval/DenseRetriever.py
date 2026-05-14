import os
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

class DenseRetriever:
    def __init__(self, model_name, docs, ids, metric="IP"):
        self.ids = ids
        self.model = SentenceTransformer(model_name)
        dim = self.model.get_embedding_dimension()
        
        safe_model_name = model_name.split('/')[-1]
        self.cache_path = f"cache_index_{safe_model_name}_{metric}_{len(docs)}.bin"

        if os.path.exists(self.cache_path):
            print(f"Loading cached index: {self.cache_path}")
            self.index = faiss.read_index(self.cache_path)
        else:
            print(f"Creating new index for {len(docs)} docs...")
            if metric == "L2":
                self.index = faiss.IndexFlatL2(dim)
            else:
                self.index = faiss.IndexFlatIP(dim)

            embeddings = self.model.encode(
                docs, 
                batch_size=128, 
                show_progress_bar=True, 
                convert_to_numpy=True
            ).astype('float32')

            if metric == "IP":
                faiss.normalize_L2(embeddings)
                
            self.index.add(embeddings)
            faiss.write_index(self.index, self.cache_path)

    def retrieve(self, query, top_k=10):
        q_emb = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False).astype('float32')
        if isinstance(self.index, faiss.IndexFlatIP):
            faiss.normalize_L2(q_emb)
        
        scores, indices = self.index.search(q_emb, top_k)
        return [(self.ids[i], float(s)) for i, s in zip(indices[0], scores[0]) if i != -1]
