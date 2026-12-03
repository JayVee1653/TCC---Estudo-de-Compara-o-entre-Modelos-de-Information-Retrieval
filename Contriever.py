import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import modules as st_modules
from typing import Optional

from Benchmark import (Corpus, DenseConfig, Queries, RetrieveOutput, announce_device, dense_search, log, pick_device,
    run_experiment,)

@dataclass
class Config(DenseConfig):
    model_name: str = "facebook/contriever-msmarco"
    model_label: str = "contriever_msmarco"
    model_title: str = "Contriever-MSMARCO"

def _load_transformer(model_name: str, attn_implementation: str = "sdpa"):
    last_exc: Optional[Exception] = None
    for kwargs in (
        {"use_safetensors": True, "attn_implementation": attn_implementation},
        {"use_safetensors": True},
        {"attn_implementation": attn_implementation},
        {},):
        try:
            return st_modules.Transformer(model_name, model_kwargs=kwargs) if kwargs else st_modules.Transformer(model_name)
        except Exception as exc:
            last_exc = exc
    log.warning("Pesos safetensors/sdpa indisponiveis para %s (%r); usando o checkpoint padrao.", model_name, last_exc)
    return st_modules.Transformer(model_name)

def build_model(cfg: Config, device) -> SentenceTransformer:
    word_embedding_model = _load_transformer(cfg.model_name, cfg.attn_implementation)
    pooling_model = st_modules.Pooling(
        word_embedding_model.get_embedding_dimension(), pooling_mode="mean")

    return SentenceTransformer(modules=[word_embedding_model, pooling_model], device=device)

def contriever_retrieve(corpus: Corpus, queries: Queries, cfg: Config) -> RetrieveOutput:
    device = pick_device()
    announce_device(device)
    model = build_model(cfg, device)
    return dense_search(model, corpus, queries, cfg, device)

if __name__ == "__main__":
    run_experiment(Config(), contriever_retrieve)