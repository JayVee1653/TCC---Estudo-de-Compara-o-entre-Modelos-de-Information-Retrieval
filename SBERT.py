import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

from dataclasses import dataclass
from sentence_transformers import SentenceTransformer

from Benchmark import (Corpus, DenseConfig, Queries, RetrieveOutput, announce_device, dense_search, pick_device,
    run_experiment,)

@dataclass
class Config(DenseConfig):
    model_name: str = "sentence-transformers/msmarco-bert-base-dot-v5"
    model_label: str = "sbert_msmarco"
    model_title: str = "SBERT-MSMARCO"

def build_model(cfg: Config, device) -> SentenceTransformer:
    try:
        return SentenceTransformer(
            cfg.model_name,
            device=device,
            model_kwargs={"attn_implementation": cfg.attn_implementation},)
    except Exception:
        return SentenceTransformer(cfg.model_name, device=device)

def sbert_retrieve(corpus: Corpus, queries: Queries, cfg: Config) -> RetrieveOutput:
    device = pick_device()
    announce_device(device)
    model = build_model(cfg, device)
    return dense_search(model, corpus, queries, cfg, device)

if __name__ == "__main__":
    run_experiment(Config(), sbert_retrieve)