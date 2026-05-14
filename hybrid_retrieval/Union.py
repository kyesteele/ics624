class UnionFuser:
    @staticmethod
    def fuse(res_s, res_d, top_k=10):
        combined = {d: s for d, s in res_s}
        for d, s in res_d:
            combined[d] = max(s, combined.get(d, 0))
        return sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
