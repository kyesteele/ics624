import math
import re
from collections import Counter

class TFIDF:
    def __init__(self, docs):
        self.docs = docs
        self.num_docs = len(docs)
        self.split_docs = [re.sub(r'[^\w\s]', '', doc).lower().split() for doc in docs]
        
        self.df = Counter()
        for doc in self.split_docs:
            unique_words = set(doc)
            for word in unique_words:
                self.df[word] += 1
        
        self.vocab = list(self.df.keys())
        self.idf = {word: math.log(self.num_docs / count) for word, count in self.df.items()}

    def calculate_score(self, query, doc_index):
        query_words = re.sub(r'[^\w\s]', '', query).lower().split()
        doc_words = self.split_docs[doc_index]
        doc_len = len(doc_words)
        
        if doc_len == 0: return 0
        
        doc_counts = Counter(doc_words)
        
        score = 0
        for word in query_words:
            if word in self.idf:
                tf = doc_counts.get(word, 0) / doc_len
                score += tf * self.idf[word]
        return score
