from collections import defaultdict

class WeightedSumFuser:
    @staticmethod
    def fuse(res_s, res_d, w=0.3, top_k=10):
        if not res_s or not res_d:
            return res_s if res_s else res_d
        scores = defaultdict(float)
        max_s = max([s for _, s in res_s] + [1e-9])
        max_d = max([s for _, s in res_d] + [1e-9])
        for d, s in res_s:
            scores[d] += w * (s / max_s)
        for d, s in res_d:
            scores[d] += (1 - w) * (s / max_d)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
