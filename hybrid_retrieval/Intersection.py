class IntersectionFuser:
    @staticmethod
    def fuse(res_s, res_d, top_k=10):
        s_ids = {d for d, _ in res_s}
        return [(d, s) for d, s in res_d if d in s_ids][:top_k]
