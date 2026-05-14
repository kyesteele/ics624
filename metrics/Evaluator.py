import time

class Evaluator:
    @staticmethod
    def calculate_mrr(results, truths):
        rr_sum = 0
        for qid, ranked_ids in results.items():
            gold = set(truths[qid])
            for i, doc_id in enumerate(ranked_ids):
                if doc_id in gold:
                    rr_sum += 1 / (i + 1)
                    break
        return rr_sum / len(truths)

    @staticmethod
    def measure_latency(func, query):
        start = time.time()
        res = func(query)
        return res, time.time() - start
