from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, docs_dict, top_k=10):
        if not candidates:
            return []
        pairs = [[query, docs_dict[cid]] for cid, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip([c[0] for c in candidates], scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
