import numpy as np

from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from typing import Optional, Tuple

from Benchmark import (BaseConfig, Corpus, Queries, RetrieveOutput, _transform_in_batches, build_corpus_texts,
    get_analyzer, run_experiment, say, sparse_search,)

@dataclass
class Config(BaseConfig):
    model_name: str = "sklearn.feature_extraction.text.TfidfVectorizer - analisador estilo Elasticsearch (BEIR)"
    model_label: str = "tfidf"
    model_title: str = "TF-IDF"
    max_features: Optional[int] = None
    ngram_range: Tuple[int, int] = (1, 1)
    analyzer: str = "elasticsearch_english"
    sublinear_tf: bool = True
    smooth_idf: bool = True
    norm: str = "l2"
    search_query_batch: int = 64
    corpus_chunk_size: int = 250_000

def build_model(cfg: Config) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=get_analyzer(cfg.analyzer, tuple(cfg.ngram_range)),
        max_features=cfg.max_features,
        sublinear_tf=cfg.sublinear_tf,
        smooth_idf=cfg.smooth_idf,
        norm=cfg.norm,
        dtype=np.float32,)

def tfidf_retrieve(corpus: Corpus, queries: Queries, cfg: Config) -> RetrieveOutput:
    vectorizer = build_model(cfg)
    corpus_ids = list(corpus)
    query_ids = list(queries)
    corpus_matrix = vectorizer.fit_transform(tqdm(build_corpus_texts(corpus), desc="Lotes"))
    print()
    say("Indexacao finalizada.")
    query_matrix = _transform_in_batches(
        vectorizer.transform, [queries[q] for q in query_ids], cfg.search_query_batch)
    say("Queries vetorizadas.")

    if not query_ids or corpus_matrix.shape[0] == 0:
        return {q_id: {} for q_id in query_ids}

    index_mb = (corpus_matrix.data.nbytes + corpus_matrix.indices.nbytes + corpus_matrix.indptr.nbytes) / 2**20
    results, device = sparse_search(query_matrix, [corpus_matrix], query_ids, corpus_ids, cfg)
    return results, {"tamanho_indice_mb": index_mb, "dispositivo_busca": device}

if __name__ == "__main__":
    run_experiment(Config(), tfidf_retrieve)