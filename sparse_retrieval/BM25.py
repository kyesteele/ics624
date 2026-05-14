import math
import re
from collections import Counter

class BM25:
    def __init__(self, docs):
        self.docs = docs
        self.num_docs = len(docs)
        self.k1 = 1.5
        self.b = 0.75
        self.split_docs = [re.sub(r'[^\w\s]', '', doc).lower().split() for doc in docs]
        self.df = Counter()
        self.vocab = set()
        for doc in self.split_docs:
            unique_words = set(doc)
            self.vocab.update(unique_words)
            for word in unique_words:
                self.df[word] += 1
        self.vocab = list(self.vocab)
        self.idf = {word: math.log((self.num_docs - count + 0.5) / (count + 0.5) + 1.0) for word, count in self.df.items()}
        self.doc_lengths = [len(doc) for doc in self.split_docs]
        self.avg_doc_length = sum(self.doc_lengths) / self.num_docs

    def calculate_score(self, query, doc_index):
        query_words = re.sub(r'[^\w\s]', '', query).lower().split()
        words = self.split_docs[doc_index]
        doc_len = self.doc_lengths[doc_index]
        doc_word_counts = Counter(words)
        score = 0
        for word in query_words:
            if word not in self.idf:
                continue
            f = doc_word_counts.get(word, 0)
            if f == 0:
                continue
            num = f * (self.k1 + 1)
            den = f + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_length))
            score += self.idf[word] * (num / den)
        return score
