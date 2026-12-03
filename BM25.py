import numpy as np

from dataclasses import dataclass
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm
from typing import Dict, List, Tuple

from Benchmark import (BaseConfig, Corpus, Queries, RetrieveOutput, _transform_in_batches, get_analyzer,
    run_experiment, say, sparse_search,)

@dataclass
class Config(BaseConfig):
    model_name: str = "Okapi BM25 (Robertson et al.) - analisador estilo Elasticsearch (BEIR)"
    model_label: str = "bm25"
    model_title: str = "BM25"
    k1: float = 1.2
    b: float = 0.75
    tie_breaker: float = 0.5
    analyzer: str = "elasticsearch_english"
    search_query_batch: int = 64
    corpus_chunk_size: int = 250_000

def build_corpus_fields(corpus: Corpus) -> Tuple[List[str], List[str]]:
    titles = [doc.get("title", "") for doc in corpus.values()]
    texts = [doc.get("text", "") for doc in corpus.values()]
    return titles, texts

def compute_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
    df = df.astype(np.float64)
    return np.log1p((n_docs - df + 0.5) / (df + 0.5))

def _long_to_int4(value: int) -> int:
    num_bits = value.bit_length()
    if num_bits < 4:
        return value
    shift = num_bits - 4
    return ((value >> shift) & 0x07) | ((shift + 1) << 3)

def _int4_to_long(code: int) -> int:
    bits = code & 0x07
    shift = (code >> 3) - 1
    return bits if shift == -1 else (bits | 0x08) << shift

_NUM_FREE_VALUES = 255 - _long_to_int4(2 ** 31 - 1)

def lucene_encode_length(length: int) -> int:
    if length < _NUM_FREE_VALUES:
        return length
    return _NUM_FREE_VALUES + _long_to_int4(length - _NUM_FREE_VALUES)

def lucene_decode_length(code: int) -> int:
    if code < _NUM_FREE_VALUES:
        return code
    return _NUM_FREE_VALUES + _int4_to_long(code - _NUM_FREE_VALUES)

def lucene_quantize_lengths(lengths: np.ndarray) -> np.ndarray:
    unique, inverse = np.unique(lengths.astype(np.int64), return_inverse=True)
    decoded = np.array(
        [lucene_decode_length(lucene_encode_length(int(u))) for u in unique], dtype=np.float64)
    return decoded[inverse]

class BM25Model:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.vectorizer = CountVectorizer(analyzer=get_analyzer(cfg.analyzer), dtype=np.float32)
        self.field_stats: Dict[str, Dict[str, float]] = {}

    def _field_matrix(self, counts: sparse.csr_matrix, name: str) -> sparse.csr_matrix:
        cfg = self.cfg
        counts.sum_duplicates()
        n_rows, vocab = counts.shape

        exact_len = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
        doc_count = int((exact_len > 0).sum())
        avgdl = float(exact_len.sum() / doc_count) if doc_count else 0.0
        df = np.bincount(counts.indices, minlength=vocab)
        idf = compute_idf(df, doc_count)
        length = lucene_quantize_lengths(exact_len)
        self.field_stats[name] = {"doc_count": doc_count, "avgdl": avgdl}

        rows = np.repeat(np.arange(n_rows), np.diff(counts.indptr))
        tf = counts.data.astype(np.float64)
        norm_len = cfg.k1 * (1.0 - cfg.b + cfg.b * (length[rows] / max(avgdl, 1e-9)))
        weights = idf[counts.indices] * tf / (tf + norm_len)

        return sparse.csr_matrix(
            (weights.astype(np.float32), counts.indices.copy(), counts.indptr.copy()),
            shape=counts.shape,)

    def fit(self, titles: List[str], texts: List[str]) -> List[sparse.csr_matrix]:
        n_docs = len(texts)
        counts = self.vectorizer.fit_transform(tqdm(list(texts) + list(titles), desc="Lotes")).tocsr()
        print()
        text_matrix = self._field_matrix(counts[:n_docs], "text")
        title_matrix = self._field_matrix(counts[n_docs:], "title")
        return [text_matrix, title_matrix]

    def transform_queries(self, texts: List[str]) -> sparse.csr_matrix:
        return self.vectorizer.transform(texts).tocsr()

def build_model(cfg: Config) -> BM25Model:
    return BM25Model(cfg)

def bm25_retrieve(corpus: Corpus, queries: Queries, cfg: Config) -> RetrieveOutput:
    model = build_model(cfg)
    corpus_ids = list(corpus)
    query_ids = list(queries)
    titles, texts = build_corpus_fields(corpus)
    corpus_matrices = model.fit(titles, texts)
    say("Indexacao finalizada.")
    query_matrix = _transform_in_batches(
        model.transform_queries, [queries[q] for q in query_ids], cfg.search_query_batch)
    say("Queries vetorizadas.")

    if not query_ids or corpus_matrices[0].shape[0] == 0:
        return {q_id: {} for q_id in query_ids}

    index_mb = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in corpus_matrices) / 2**20
    results, device = sparse_search(query_matrix, corpus_matrices, query_ids, corpus_ids, cfg)
    return results, {"tamanho_indice_mb": index_mb, "dispositivo_busca": device}

if __name__ == "__main__":
    run_experiment(Config(), bm25_retrieve)