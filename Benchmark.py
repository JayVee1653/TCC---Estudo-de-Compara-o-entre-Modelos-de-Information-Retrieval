import contextlib
import gc
import glob
import gzip
import importlib.metadata as importlib_metadata
import itertools
import json
import logging
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import platform
import pytrec_eval
import queue
import random
import re
import sys
import threading
import time
import warnings

from beir import util
from beir.datasets.data_loader import GenericDataLoader
from dataclasses import asdict, dataclass, field
from scipy import sparse
from tqdm import tqdm
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:
    torch = None

try:
    from nltk.stem import PorterStemmer
except ImportError:
    PorterStemmer = None

try:
    import psutil
except ImportError:
    psutil = None

os.environ["HF_TOKEN"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

warnings.filterwarnings("ignore", message=r".*AOTriton backend.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Sparse CSR tensor support is in beta.*", category=UserWarning)

log = logging.getLogger("benchmark_ir")

_orig_tqdm_init = tqdm.__init__

def _tqdm_init_pt(self, *args, **kwargs):
    if kwargs.get("desc") == "Loading weights":
        kwargs["desc"] = "Carregando pesos"
    _orig_tqdm_init(self, *args, **kwargs)

tqdm.__init__ = _tqdm_init_pt

Corpus = Dict[str, Dict[str, str]]
Queries = Dict[str, str]
Qrels = Dict[str, Dict[str, int]]
Results = Dict[str, Dict[str, float]]
RetrieveOutput = Union[Results, Tuple[Results, Mapping[str, Any]]]

MAX_QUERY_LEN = {"scifact": 64, "arguana": 512, "nfcorpus": 32, "dbpedia-entity": 32}

def max_query_len_for(dataset: str) -> int:
    if dataset not in MAX_QUERY_LEN:
        raise ValueError(
            f"max_query_len nao definido para o dataset {dataset!r}. "
            f"Datasets conhecidos: {sorted(MAX_QUERY_LEN)}.")
    return MAX_QUERY_LEN[dataset]

PUBLISHED_NDCG10 = {
    "bm25": ("BEIR (Thakur et al., 2021), BM25 Elasticsearch",
             {"scifact": 0.665, "arguana": 0.315, "nfcorpus": 0.325, "dbpedia-entity": 0.313},
             "No ArguAna o BM25 do artigo BEIR e menor que o de implementacoes posteriores (ex.: Vespa, 0.393)."),
    "contriever_msmarco": ("Contriever (Izacard et al.), repositorio oficial, contriever-msmarco",
                           {"scifact": 0.677, "arguana": 0.446, "nfcorpus": 0.328, "dbpedia-entity": 0.413}, None),
    "colbert": ("ColBERTv2 (Santhanam et al., 2022), Tabela 5a",
                {"scifact": 0.693, "arguana": 0.463, "nfcorpus": 0.338, "dbpedia-entity": 0.446},
                "Protocolo do artigo: doc_maxlen=300 e query_maxlen=32 (300 no ArguAna); compare com os max_len usados aqui."),}

@dataclass
class BaseConfig:
    dataset: str = "dbpedia-entity"
    model_name: str = ""
    model_label: str = ""
    model_title: str = ""
    top_k: int = 100
    k_metrics: Tuple[int, ...] = (1, 5, 10, 20, 50, 100)
    paired_metrics: Tuple[str, ...] = ("ndcg_cut_10", "recall_10", "recall_100", "mrr_10", "map_cut_10")
    seed: int = 42
    bootstrap_resamples: int = 10000
    permutation_resamples: int = 10000
    primary_metric: str = "ndcg_cut_10"
    qual_sample_count: int = 30
    qual_top_docs: int = 10
    qual_relevant_docs: int = 10
    doc_preview_chars: int = 400
    ignore_self_retrieval: Optional[bool] = None
    recompute_from_run: bool = False
    compress_run: bool = False
    use_gpu_search: bool = True
    model_metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.primary_metric not in self.paired_metrics:
            raise ValueError(f"primary_metric={self.primary_metric!r} precisa estar em paired_metrics={self.paired_metrics}.")
        if self.ignore_self_retrieval is None:
            self.ignore_self_retrieval = self.dataset == "arguana"

    @property
    def output_dir(self) -> str:
        return os.path.join("resultados", f"{self.model_label}_{self.dataset}")

@dataclass
class DenseConfig(BaseConfig):
    similarity: str = "dot"
    batch_size: int = 128
    search_query_batch: int = 128
    corpus_chunk_size: int = 250_000
    max_doc_len: int = 512
    max_query_len: Optional[int] = None
    normalize_embeddings: bool = False
    fp16: bool = True
    attn_implementation: str = "sdpa"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_query_len is None:
            self.max_query_len = max_query_len_for(self.dataset)

ES_ENGLISH_STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split())

_APOSTROPHES = "'\u2019\uff07"
_MID_LETTER = "['\u2019\uff07.:]"
_MID_NUM = "['\u2019\uff07.,;]"

_TOKEN = re.compile(rf"(?u)\w+(?:(?:(?<=[^\W\d_]){_MID_LETTER}(?=[^\W\d_])|(?<=\d){_MID_NUM}(?=\d))\w+)*")

def say(message: str) -> None:
    print(message, end="\n\n", flush=True)

def pick_device() -> "torch.device": # type: ignore
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def announce_device(device: "torch.device") -> None: # type: ignore
    say(f"Dispositivo ativo: {'GPU' if device.type in ('cuda', 'mps') else 'CPU'}")

def amp_enabled(cfg: Any, device: "torch.device") -> bool: # type: ignore
    return bool(cfg.fp16 and device.type == "cuda")

def get_analyzer(name: str, ngram_range: Tuple[int, int] = (1, 1)) -> Callable[[str], List[str]]:
    if name != "elasticsearch_english":
        raise ValueError(f"Analisador desconhecido: {name!r}. Disponivel: 'elasticsearch_english'.")
    if PorterStemmer is None:
        raise ImportError("O analisador estilo Elasticsearch requer nltk (pip install nltk).")

    stemmer = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
    cache: Dict[str, str] = {}
    lo, hi = ngram_range

    def analyze(text: str) -> List[str]:
        tokens: List[str] = []
        for tok in _TOKEN.findall(text):
            if len(tok) > 2 and tok[-2] in _APOSTROPHES and tok[-1] in "sS":
                tok = tok[:-2]
            tok = tok.lower()
            if not tok or tok in ES_ENGLISH_STOP_WORDS:
                continue
            if tok not in cache:
                cache[tok] = stemmer.stem(tok)
            tokens.append(cache[tok])
        if (lo, hi) == (1, 1):
            return tokens
        return [" ".join(tokens[i:i + n]) for n in range(lo, hi + 1) for i in range(len(tokens) - n + 1)]

    return analyze

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

def sanitize(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, ndigits) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist(), ndigits)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(obj, ndigits)
    return obj

_NUM = r"(?:-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|null)"

_JSON_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"' rf"|\[\s*({_NUM}(?:\s*,\s*{_NUM})*)\s*\]")

def _compact_numeric_arrays(text: str) -> str:
    def repl(m: "re.Match") -> str:
        if m.group(1) is None:
            return m.group(0)
        return "[" + re.sub(r"\s+", " ", m.group(1)) + "]"
    return _JSON_TOKEN.sub(repl, text)

def save_json(data: Any, path: str, ndigits: int = 6) -> None:
    data = sanitize(data, ndigits)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    text = _compact_numeric_arrays(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def get_relevant_ids(query_qrels: Mapping[str, int]) -> set:
    return {doc_id for doc_id, score in query_qrels.items() if score > 0}

def load_data(cfg: BaseConfig) -> Tuple[Corpus, Queries, Qrels]:
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{cfg.dataset}.zip"
    data_path = util.download_and_unzip(url, "datasets")
    say("Download do Dataset concluido.")
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
    print()
    say("Dataset carregado.")
    return corpus, queries, qrels

def build_corpus_texts(corpus: Corpus) -> List[str]:
    return [(doc.get("title", "") + " " + doc.get("text", "")).strip() for doc in corpus.values()]

def normalize_results(results: Results, top_k: int, ignore_self: bool = False) -> Results:
    clean = {}
    for q_id, docs in results.items():
        ranked = sorted(((d, s) for d, s in docs.items() if not (ignore_self and d == q_id)), key=lambda x: -x[1])
        clean[q_id] = dict(ranked[:top_k])
    return clean

def _find_run_path(output_dir: str, model_title: str, dataset: str) -> Optional[str]:
    base = os.path.join(output_dir, f"Run {model_title} - {dataset}")
    for ext in (".txt.gz", ".txt"):
        if os.path.exists(base + ext):
            return base + ext
    return None

def save_run(results: Results, cfg: BaseConfig, output_dir: str) -> str:
    ext, alt_ext = (".txt.gz", ".txt") if cfg.compress_run else (".txt", ".txt.gz")
    base = os.path.join(output_dir, f"Run {cfg.model_title} - {cfg.dataset}")
    path, alt_path = base + ext, base + alt_ext
    opener = gzip.open if cfg.compress_run else open
    with opener(path, "wt", encoding="utf-8") as f:
        for q_id, docs in results.items():
            ranked = sorted(docs.items(), key=lambda item: -item[1])
            for rank, (doc_id, score) in enumerate(ranked, 1):
                f.write(f"{q_id}\tQ0\t{doc_id}\t{rank}\t{score:.10g}\t{cfg.model_label}\n")
    if os.path.exists(alt_path):
        os.remove(alt_path)
    return path

def load_run(path: str, query_ids: Optional[Sequence[str]] = None) -> Results:
    results: Results = {q_id: {} for q_id in (query_ids or [])}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            q_id, _, doc_id, _, score, _ = line.rstrip("\n").split("\t")
            results.setdefault(q_id, {})[doc_id] = float(score)
    return results

_NO_RESULT_DOC = "__sem_resultado__"

def _fill_empty(results: Results) -> Results:
    return {q: (docs if docs else {_NO_RESULT_DOC: 0.0}) for q, docs in results.items()}

def per_query_metrics(qrels: Qrels, results: Results, k_values: List[int]) -> Dict[str, Dict[str, float]]:
    results = _fill_empty(results)
    measures = {f"{m}.{k}" for m in ("ndcg_cut", "map_cut", "recall", "P") for k in k_values}
    per_query = pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(results)

    for q_id, metrics in per_query.items():
        relevant = get_relevant_ids(qrels.get(q_id, {}))
        ranked = sorted(results[q_id].items(), key=lambda item: item[1], reverse=True)
        first_hit = next((r for r, (d, _) in enumerate(ranked, 1) if d in relevant), None)
        for k in k_values:
            metrics[f"mrr_{k}"] = 1.0 / first_hit if (first_hit is not None and first_hit <= k) else 0.0
    return per_query

def per_query_table(
    per_query: Dict[str, Dict[str, float]],
    selected_metrics: Optional[Sequence[str]] = None,) -> Dict[str, Any]:
    if not per_query:
        return {"query_ids": [], "metricas": {}}
    ids = sorted(per_query)
    available = set(next(iter(per_query.values())))
    if selected_metrics is not None:
        names = [m for m in selected_metrics if m in available]
        missing = [m for m in selected_metrics if m not in available]
        if missing:
            log.warning("Metricas pareadas ausentes e ignoradas: %s", missing)
    else:
        names = sorted(available)
    return {"query_ids": ids, "metricas": {name: [per_query[q][name] for q in ids] for name in names},}

def sample_std(values: Any) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr.std(ddof=1)) if arr.size > 1 else 0.0

def bootstrap_ci(values: List[float], n_boot: int, seed: int) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "media": float(arr.mean()),
        "desvio_padrao": sample_std(arr),
        "ic95_inferior": float(low),
        "ic95_superior": float(high),}

def summarize_metrics(
    per_query: Dict[str, Dict[str, float]],
    k_values: Sequence[int],
    n_boot: int,
    seed: int,) -> Dict[str, Dict[str, Dict[str, float]]]:
    ids = sorted(per_query)
    families = (("ndcg", "ndcg_cut"), ("map", "map_cut"), ("mrr", "mrr"), ("precisao", "P"), ("recall", "recall"))
    return {
        label: {f"@{k}": bootstrap_ci([per_query[q][f"{prefix}_{k}"] for q in ids], n_boot, seed) for k in k_values}
        for label, prefix in families}

def compute_pr_curve(qrels: Qrels, results: Results, top_k: int) -> Dict[str, List[float]]:
    precisions, recalls = [], []
    ks = np.arange(1, top_k + 1)

    for q_id, docs in results.items():
        relevant = get_relevant_ids(qrels.get(q_id, {}))
        top_docs = list(docs)[:top_k]
        hits = np.zeros(top_k)
        hits[:len(top_docs)] = [doc_id in relevant for doc_id in top_docs]
        cum_hits = np.cumsum(hits)
        precisions.append(cum_hits / ks)
        recalls.append(cum_hits / len(relevant) if relevant else np.zeros(top_k))

    if not precisions:
        zeros = [0.0] * top_k
        return {"k": ks.tolist(), "precisao": zeros, "recall": zeros}

    return {
        "k": ks.tolist(),
        "precisao": np.mean(precisions, axis=0).tolist(),
        "recall": np.mean(recalls, axis=0).tolist(),}

def compare_with_literature(cfg: BaseConfig, metrics: Dict) -> Optional[Dict[str, Any]]:
    source, values, note = PUBLISHED_NDCG10.get(cfg.model_label, (None, {}, None))
    published = values.get(cfg.dataset)
    if published is None:
        return None
    stats = metrics["ndcg"]["@10"]
    return {
        "fonte": source,
        "observacao": note,
        "ndcg_cut_10_publicado": published,
        "ndcg_cut_10_obtido": stats["media"],
        "diferenca_obtido_menos_publicado": stats["media"] - published,
        "ic95_obtido": [stats["ic95_inferior"], stats["ic95_superior"]],
        "publicado_dentro_do_ic95": stats["ic95_inferior"] <= published <= stats["ic95_superior"],}

def build_comparative_qualitative(
    cfg: BaseConfig,
    corpus: Corpus,
    queries: Mapping[str, str],
    qrels: Qrels,) -> Optional[str]:
    patterns = (
        os.path.join("resultados", f"*_{cfg.dataset}", f"Run * - {cfg.dataset}.txt.gz"),
        os.path.join("resultados", f"*_{cfg.dataset}", f"Run * - {cfg.dataset}.txt"),)
    run_files: Dict[str, str] = {}
    prefix, suffix = "Run ", f" - {cfg.dataset}"
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            fname = os.path.basename(path)
            stem = fname[:-7] if fname.endswith(".txt.gz") else fname[:-4]
            if stem.startswith(prefix) and stem.endswith(suffix):
                run_files.setdefault(stem[len(prefix) : -len(suffix)], path)

    if not run_files:
        return None

    models_runs: Dict[str, Results] = {
        title: normalize_results(load_run(path, list(queries.keys())), cfg.top_k, cfg.ignore_self_retrieval)
        for title, path in sorted(run_files.items())}

    query_ids = sorted(set.intersection(*(set(r) for r in models_runs.values())))
    n = min(cfg.qual_sample_count, len(query_ids))
    sample_indices = sorted(random.Random(cfg.seed).sample(range(len(query_ids)), n))

    analysis = []
    for idx in sample_indices:
        q_id = query_ids[idx]
        relevant = get_relevant_ids(qrels.get(q_id, {}))
        gold_docs = [
            {
                "doc_id": doc_id,
                "titulo": corpus.get(doc_id, {}).get("title", ""),
                "previa": corpus.get(doc_id, {}).get("text", "")[: cfg.doc_preview_chars].replace("\n", " ").strip(),}
            for doc_id in sorted(relevant)[: cfg.qual_relevant_docs]]

        per_model_entry = {}
        for title, results in models_runs.items():
            ranked = results.get(q_id, {})
            scores = np.array(list(ranked.values()), dtype=float)
            score_stats = {
                "score_maximo": float(scores.max()),
                "score_minimo_top_k": float(scores.min()),
                "media_top_k": float(scores.mean()),
                "desvio_padrao_top_k": sample_std(scores),} if scores.size else {}

            first_hit = next((r for r, d in enumerate(ranked, 1) if d in relevant), None)
            show_n = min(first_hit, cfg.qual_top_docs) if first_hit else cfg.qual_top_docs
            top_docs = []
            for rank, (doc_id, score) in enumerate(list(ranked.items())[:show_n], 1):
                doc = corpus.get(doc_id, {})
                top_docs.append({
                    "rank": rank,
                    "doc_id": doc_id,
                    "titulo": doc.get("title", ""),
                    "score": float(score),
                    "relevante": doc_id in relevant,
                    "previa": doc.get("text", "")[: cfg.doc_preview_chars].replace("\n", " ").strip(),})

            per_model_entry[title] = {
                "rank_primeiro_relevante": first_hit,
                "distribuicao_scores": score_stats,
                "top_documentos_recuperados": top_docs,}

        analysis.append({
            "query_id": q_id,
            "texto_query": queries.get(q_id, ""),
            "total_documentos_relevantes": len(relevant),
            "documentos_relevantes_reais": gold_docs,
            "modelos": per_model_entry,})

    out_dir = os.path.join("resultados", f"comparacao_{cfg.dataset}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"Qualitativa - {cfg.dataset}.json")
    save_json({
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "n_queries_amostradas": len(analysis),
        "modelos": sorted(models_runs),
        "amostras": analysis,}, out_path, ndigits=6)
    return out_path

def _save_fig(path: str) -> str:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path

def _grouped_barh(
    series: Sequence[Tuple[str, List[float], str]],
    k_labels: List[str],
    height: float,
    title: str,
    path: str,) -> str:
    y = np.arange(len(k_labels))
    fig, ax = plt.subplots(figsize=(16, 9))

    for i, (name, values, color) in enumerate(series):
        bars = ax.barh(y + i * height, values, height, label=name, color=color, alpha=0.8)
        for bar, val in zip(bars, values):
            if np.isfinite(val):
                ax.text(
                    bar.get_width() + 0.01,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{float(val):.3f}",
                    ha="left",
                    va="center",
                    fontsize=8,)

    ax.set_xlabel("Valor", fontsize=12)
    ax.set_ylabel("Metricas @K", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_yticks(y + height * (len(series) - 1) / 2)
    ax.set_yticklabels(k_labels, fontsize=11)
    ax.invert_yaxis()
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="x", linestyle="--")
    ax.set_xlim(0, 1.1)
    return _save_fig(path)

def save_metric_plot(metrics: Dict, cfg: BaseConfig, output_dir: str) -> str:
    k_labels = [f"@{k}" for k in cfg.k_metrics]
    specs = [("NDCG", "ndcg", "#8e44ad"), ("MAP", "map", "#2980b9"), ("MRR", "mrr", "#e67e22")]
    series = [
        (name, [float(metrics[key].get(k, {}).get("media", float("nan"))) for k in k_labels], color)
        for name, key, color in specs]
    path = os.path.join(output_dir, f"Grafico {cfg.model_title} - {cfg.dataset}.png")
    return _grouped_barh(series, k_labels, 0.25, f"Desempenho do {cfg.model_label} no {cfg.dataset}", path)

def save_precision_recall_plot(pr_curve: Dict[str, List[float]], cfg: BaseConfig, output_dir: str) -> str:
    recall = np.asarray(pr_curve["recall"])
    precision = np.asarray(pr_curve["precisao"])
    ks = [k for k in cfg.k_metrics if 1 <= k <= len(recall)]
    series = [
        ("Precisao", [float(precision[k - 1]) for k in ks], "#8e44ad"),
        ("Recall", [float(recall[k - 1]) for k in ks], "#2980b9"),]
    path = os.path.join(output_dir, f"Precisao e Revocacao {cfg.model_title} - {cfg.dataset}.png")
    return _grouped_barh(
        series, [f"@{k}" for k in ks], 0.35,
        f"Precisao e Recall do {cfg.model_label} no {cfg.dataset}", path)

def save_precision_recall_curve_plot(pr_curve: Dict[str, List[float]], cfg: BaseConfig, output_dir: str) -> str:
    recall = np.asarray(pr_curve["recall"])
    precision = np.asarray(pr_curve["precisao"])
    offsets = [(15, 15), (15, -15), (-15, 15), (-15, -15)]
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.plot(recall, precision, "-", linewidth=2.5, color="#2c3e50")

    for i, k in enumerate(cfg.k_metrics):
        if not 1 <= k <= len(recall):
            continue
        r, p = recall[k - 1], precision[k - 1]
        ax.plot(r, p, "o", markersize=11, color="#8e44ad", markeredgecolor="#2c3e50", markeredgewidth=2)
        ax.annotate(
            f"@K={k}",
            (r, p),
            textcoords="offset points",
            xytext=offsets[i % len(offsets)],
            ha="center",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),)

    ax.set_xlabel("Recall@k", fontsize=13)
    ax.set_ylabel("Precisao@k", fontsize=13)
    ax.set_title(
        f"Precisao x Recall (k=1..{len(recall)}) - {cfg.model_label} no {cfg.dataset}",
        fontsize=14,
        fontweight="bold",)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, min(1.0, float(recall.max()) * 1.1 + 0.02))
    ax.set_ylim(0, min(1.05, float(precision.max()) * 1.1 + 0.02))
    return _save_fig(os.path.join(output_dir, f"Curva Precisao x Recall {cfg.model_title} - {cfg.dataset}.png"))

def save_comparison_plot(cfg: BaseConfig, names: List[str], means: np.ndarray, resources: Dict, out_dir: str,
                         metric_label: str = "NDCG@10") -> str:
    ndcg = [float(m) for m in means]

    def pick(n: str, *keys: str) -> Optional[float]:
        for key in keys:
            value = resources.get(n, {}).get(key)
            if value is not None:
                return value
        return None

    tempo = [pick(n, "tempo_total_segundos") for n in names]
    gpu = [pick(n, "memoria_gpu_reservada_pico_mb", "memoria_gpu_pico_mb") for n in names]
    ram = [pick(n, "memoria_ram_pico_mb") for n in names]
    indice = [pick(n, "tamanho_indice_mb") for n in names]
    panels = [
        (f"{metric_label}", ndcg, "#8e44ad", 3, True),
        ("Tempo total, do carregamento do modelo ao fim (segundos)", tempo, "#2980b9", 1, False),
        ("Memória gasta - pico reservado na GPU (MB)", gpu, "#e67e22", 0, False),
        ("Memória gasta - pico de RAM anônima (MB)", ram, "#27ae60", 0, False),
        ("Tamanho do índice (MB)", indice, "#c0392b", 1, False),]
    fig, axes = plt.subplots(1, 5, figsize=(32, 7))

    for ax, (title, vals, color, nd, descending) in zip(axes, panels):
        order = sorted(range(len(names)),
                       key=lambda i: (vals[i] is None, 0 if vals[i] is None else (-vals[i] if descending else vals[i])))
        p_names = [names[i] for i in order]
        p_vals = [vals[i] for i in order]
        arr = [float(v) if v is not None else 0.0 for v in p_vals]
        top = max(arr) if max(arr) > 0 else 1.0
        y = np.arange(len(p_names))
        ax.barh(y, arr, color=color, alpha=0.8, edgecolor="black")
        for yi, v, a in zip(y, p_vals, arr):
            ax.text(a + top * 0.01, yi, f"{float(v):.{nd}f}" if v is not None else "N/D",
                    va="center", ha="left", fontsize=10)
        ax.set_yticks(y)
        ax.set_yticklabels(p_names, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlim(0, top * 1.2)
        ax.set_xlabel(title, fontsize=12)
        ax.set_title(title + (" - maior para menor" if descending else " - menor para maior"), fontsize=12)
        ax.grid(True, alpha=0.3, axis="x", linestyle="--")

    fig.suptitle(f"Desempenho dos modelos no {cfg.dataset}", fontsize=15, fontweight="bold")
    return _save_fig(os.path.join(out_dir, f"Desempenho dos modelos - {cfg.dataset}.png"))

def _transform_in_batches(transform: Callable, texts: List[str], batch_size: int):
    if not texts:
        return transform(texts)
    parts = [transform(texts[i : i + batch_size]) for i in tqdm(range(0, len(texts), batch_size), desc="Lotes")]
    print()
    return sparse.vstack(parts).tocsr()

def _topk_cpu(scores: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    n_docs = scores.shape[1]
    if k < n_docs:
        idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    else:
        idx = np.tile(np.arange(n_docs), (scores.shape[0], 1))
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1)
    return (np.take_along_axis(part, order, axis=1), np.take_along_axis(idx, order, axis=1),)

def _collect_sparse(generator: Iterator[Tuple[np.ndarray, np.ndarray]], query_ids: List[str], corpus_ids: List[str]) -> Results:
    results: Results = {}
    position = 0
    for top_scores, top_idx in generator:
        for j in range(top_scores.shape[0]):
            pairs = [(float(s), int(i)) for s, i in zip(top_scores[j], top_idx[j]) if s > 0]
            pairs.sort(key=lambda p: (-p[0], p[1]))
            results[query_ids[position]] = {corpus_ids[i]: s for s, i in pairs}
            position += 1
    return results

def prefetch(items: Sequence[Any], prepare_fn: Callable[[Any], Any], maxsize: int = 2) -> Iterator[Any]:
    q_items: "queue.Queue[Any]" = queue.Queue(maxsize=maxsize)
    sentinel = object()
    stop_event = threading.Event()
    errors: List[BaseException] = []

    def producer() -> None:
        try:
            for item in items:
                if stop_event.is_set():
                    break
                prepared = prepare_fn(item)
                while not stop_event.is_set():
                    try:
                        q_items.put(prepared, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            errors.append(exc)
            stop_event.set()
        finally:
            while True:
                try:
                    q_items.put(sentinel, timeout=0.1)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        try:
                            q_items.get_nowait()
                        except queue.Empty:
                            pass

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    try:
        for _ in tqdm(range(len(items)), desc="Lotes"):
            item = q_items.get()
            if item is sentinel:
                break
            yield item
        if errors:
            raise errors[0]
    finally:
        stop_event.set()
        while not q_items.empty():
            try:
                q_items.get_nowait()
            except queue.Empty:
                break
        thread.join()

def _combine_fields(parts: List[Any], tie_breaker: float, maximum: Callable) -> Any:
    if len(parts) == 1:
        return parts[0]
    best = total = parts[0]
    for part in parts[1:]:
        best, total = maximum(best, part), total + part
    return best + tie_breaker * (total - best)

def _search_cpu(query_matrix, matrices, k: int, chunk: int, tie_breaker: float) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    from sklearn.metrics.pairwise import linear_kernel
    for start in tqdm(range(0, query_matrix.shape[0], chunk), desc="Lotes"):
        q = query_matrix[start : start + chunk]
        scores = _combine_fields([linear_kernel(q, m) for m in matrices], tie_breaker, np.maximum)
        yield _topk_cpu(scores, k)
        del scores
    print()

def _search_gpu(
    query_matrix, matrices, k: int, chunk: int, corpus_chunk: int, tie_breaker: float,) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    device = torch.device("cuda")
    matrices = [m.tocsr() for m in matrices]
    n_queries, n_docs = query_matrix.shape[0], matrices[0].shape[0]
    k_eff = min(k, n_docs)

    q_ranges = [(s, min(s + chunk, n_queries)) for s in range(0, n_queries, chunk)]
    q_batches = [
        torch.from_numpy(query_matrix[s:e].astype(np.float32).T.toarray(order="C")).to(device)
        for s, e in q_ranges]

    best_s = torch.full((n_queries, k_eff), float("-inf"), device=device)
    best_i = torch.zeros((n_queries, k_eff), dtype=torch.long, device=device)

    def prep(c_start: int):
        fields = []
        for matrix in matrices:
            sub = matrix[c_start : c_start + corpus_chunk]
            fields.append((
                np.ascontiguousarray(sub.indptr, dtype=np.int64),
                np.ascontiguousarray(sub.indices, dtype=np.int64),
                np.ascontiguousarray(sub.data, dtype=np.float32),
                sub.shape,))
        return c_start, fields

    for c_start, fields in prefetch(list(range(0, n_docs, corpus_chunk)), prep, maxsize=2):
        blocks = [
            torch.sparse_csr_tensor(
                torch.from_numpy(indptr).to(device),
                torch.from_numpy(indices).to(device),
                torch.from_numpy(data).to(device),
                size=shape,
                device=device,)
            for indptr, indices, data, shape in fields]
        for (q_s, q_e), q_t in zip(q_ranges, q_batches):
            scores = _combine_fields([block @ q_t for block in blocks], tie_breaker, torch.maximum)
            cs, ci = torch.topk(scores, k=min(k_eff, scores.shape[0]), dim=0)
            merged_s = torch.cat([best_s[q_s:q_e], cs.T], dim=1)
            merged_i = torch.cat([best_i[q_s:q_e], ci.T + c_start], dim=1)
            top_s, pos = torch.topk(merged_s, k=k_eff, dim=1)
            best_s[q_s:q_e] = top_s
            best_i[q_s:q_e] = merged_i.gather(1, pos)
            del scores, cs, ci, merged_s, merged_i, pos
        del blocks, fields

    print()
    out_s, out_i = best_s.cpu().numpy(), best_i.cpu().numpy()
    del q_batches, best_s, best_i
    torch.cuda.empty_cache()
    yield out_s, out_i

def sparse_search(
    query_matrix, corpus_matrices, query_ids: List[str], corpus_ids: List[str], cfg: BaseConfig,) -> Tuple[Results, str]:
    k, tie_breaker = cfg.top_k + 1, getattr(cfg, "tie_breaker", 0.0)
    use_gpu = bool(cfg.use_gpu_search and torch is not None and torch.cuda.is_available())
    results, device = None, "CPU"
    if use_gpu:
        try:
            results = _collect_sparse(
                _search_gpu(query_matrix, corpus_matrices, k, cfg.search_query_batch, cfg.corpus_chunk_size, tie_breaker),
                query_ids, corpus_ids)
            _cuda_sync()
            device = "GPU"
        except Exception as exc:
            log.warning("Busca na GPU falhou (%r); usando CPU.", exc)
            torch.cuda.empty_cache()
            device = "CPU (fallback: a busca na GPU falhou)"
    if results is None:
        results = _collect_sparse(
            _search_cpu(query_matrix, corpus_matrices, k, cfg.search_query_batch, tie_breaker), query_ids, corpus_ids)
    say(f"Buscas finalizadas (dispositivo da busca: {device}).")
    return results, device

class PeakRamMonitor:

    def __init__(self, interval: float = 1):
        self.interval = interval
        self.peak_bytes = 0
        self.peak_rss_bytes = 0
        self.base_mb: Optional[float] = None
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _anonymous_bytes(self, info: Any) -> int:
        shared = getattr(info, "shared", None)
        if shared is not None:
            return max(int(info.rss) - int(shared), 0)
        try:
            return int(self._process.memory_full_info().uss)
        except Exception:
            return int(info.rss)

    def _sample(self) -> None:
        info = self._process.memory_info()
        self.peak_rss_bytes = max(self.peak_rss_bytes, int(info.rss))
        self.peak_bytes = max(self.peak_bytes, self._anonymous_bytes(info))

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self) -> None:
        if self._process is None:
            log.warning("psutil nao instalado: pico de RAM nao sera medido (pip install psutil).")
            return
        self._sample()
        self.base_mb = self.peak_bytes / 2**20
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Optional[float]:
        if self._process is None:
            return None
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        return self.peak_bytes / 2**20

def _cuda_sync() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()

def warmup_device() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    if total < 1:
        return "menos de 1 segundo"
    parts = []
    for value, singular, plural in ((total // 3600, "hora", "horas"),
                                    (total % 3600 // 60, "minuto", "minutos"),
                                    (total % 60, "segundo", "segundos")):
        if value:
            parts.append(f"{value} {singular if value == 1 else plural}")
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " e " + parts[-1]

def collect_environment() -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "sistema": platform.platform(),
        "cpu": platform.processor() or None,
        "nucleos_cpu": os.cpu_count(),}
    if psutil is not None:
        env["ram_total_mb"] = psutil.virtual_memory().total / 2**20
    if torch is not None and torch.cuda.is_available():
        hip_version = getattr(torch.version, "hip", None)
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_memoria_total_mb"] = torch.cuda.get_device_properties(0).total_memory / 2**20
        env["backend_gpu"] = "ROCm/HIP" if hip_version else "CUDA"
        env["cuda"] = torch.version.cuda
        env["hip"] = hip_version
    packages = {}
    for name in ("torch", "transformers", "sentence-transformers", "beir", "pytrec-eval",
                 "scikit-learn", "numpy", "scipy", "nltk", "huggingface-hub", "psutil"):
        try:
            packages[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            packages[name] = None
    env["pacotes"] = packages
    return env

def _read_all(prefix: str, cfg: BaseConfig) -> List[Dict]:
    pattern = os.path.join("resultados", f"*_{cfg.dataset}", f"{prefix} * - {cfg.dataset}.json")
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out

def _holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted

RESOURCE_RANKINGS = (
    "tempo_total_segundos",
    "memoria_gpu_pico_mb",
    "memoria_gpu_reservada_pico_mb",
    "memoria_ram_pico_mb",
    "tamanho_indice_mb",)

def _cohens_dz(diff: np.ndarray) -> float:
    sd = sample_std(diff)
    return float(diff.mean() / sd) if sd > 1e-12 else 0.0

def _paired_metric_tests(cfg: BaseConfig, per_model: Dict[str, Dict[str, float]]) -> Optional[Tuple[Dict, List[str], np.ndarray]]:
    names = sorted(per_model)
    ids = sorted(set.intersection(*(set(d) for d in per_model.values())))
    scores = np.array([[per_model[n][q] for q in ids] for n in names], dtype=float)
    scores = scores[:, np.isfinite(scores).all(axis=0)]
    n_q = scores.shape[1]
    if n_q == 0:
        return None

    rng = np.random.default_rng(cfg.seed)
    boot_idx = rng.integers(0, n_q, size=(cfg.bootstrap_resamples, n_q), dtype=np.int32)
    n_perm = cfg.permutation_resamples

    comparisons = []
    beats_ci = {n: [] for n in names}
    for i, j in itertools.combinations(range(len(names)), 2):
        diff = scores[i] - scores[j]
        obs = float(diff.mean())

        boot = np.concatenate([diff[boot_idx[s : s + 1000]].mean(axis=1) for s in range(0, len(boot_idx), 1000)])
        low, high = np.percentile(boot, [2.5, 97.5])
        if low > 0:
            beats_ci[names[i]].append(names[j])
        elif high < 0:
            beats_ci[names[j]].append(names[i])
        p_boot = (1 + np.sum(np.abs(boot - obs) >= abs(obs) - 1e-12)) / (len(boot) + 1)

        perm_rng = np.random.default_rng(cfg.seed + 1)
        extreme = 0
        for s in range(0, n_perm, 1000):
            size = min(1000, n_perm - s)
            signs = perm_rng.integers(0, 2, size=(size, n_q), dtype=np.int8) * 2 - 1
            extreme += int(np.sum(np.abs((signs * diff).mean(axis=1)) >= abs(obs) - 1e-12))
        p_perm = (1 + extreme) / (n_perm + 1)

        comparisons.append({
            "modelo_a": names[i],
            "modelo_b": names[j],
            "diferenca_media_a_menos_b": obs,
            "ic95_inferior": float(low),
            "ic95_superior": float(high),
            "tamanho_efeito_dz": _cohens_dz(diff),
            "p_bootstrap": float(p_boot),
            "p_permutacao": float(p_perm),
            "vitorias_a": int(np.sum(diff > 1e-9)),
            "empates": int(np.sum(np.abs(diff) <= 1e-9)),
            "derrotas_a": int(np.sum(diff < -1e-9)),})

    beats_boot = {n: [] for n in names}
    beats_perm = {n: [] for n in names}
    holm_boot = _holm_bonferroni([c["p_bootstrap"] for c in comparisons])
    holm_perm = _holm_bonferroni([c["p_permutacao"] for c in comparisons])
    for comp, p_b, p_p in zip(comparisons, holm_boot, holm_perm):
        comp["p_bootstrap_holm"] = float(p_b)
        comp["p_permutacao_holm"] = float(p_p)
        comp["significativo_holm_0_05"] = bool(p_b < 0.05)
        comp["significativo_permutacao_holm_0_05"] = bool(p_p < 0.05)
        diff_mean = comp["diferenca_media_a_menos_b"]
        if diff_mean != 0:
            winner, loser = (comp["modelo_a"], comp["modelo_b"]) if diff_mean > 0 else (comp["modelo_b"], comp["modelo_a"])
            if p_b < 0.05:
                beats_boot[winner].append(loser)
            if p_p < 0.05:
                beats_perm[winner].append(loser)

    means = scores.mean(axis=1)
    ranking = [{
        "posicao": pos,
        "modelo": names[k],
        "media": float(means[k]),
        "superior_a_com_ic95_excluindo_zero": beats_ci[names[k]],
        "superior_a_com_holm_0_05": beats_boot[names[k]],
        "superior_a_com_permutacao_holm_0_05": beats_perm[names[k]],}
        for pos, k in enumerate(np.argsort(-means), 1)]

    return {"n_queries": n_q, "ranking": ranking, "comparacoes": comparisons}, names, means

def _resource_rankings(names: List[str], resources: Dict) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in RESOURCE_RANKINGS:
        have = sorted((n for n in names if resources.get(n, {}).get(key) is not None),
                      key=lambda n: resources[n][key])
        out[f"ranking_{key}"] = [{"posicao": pos, "modelo": n, key: resources[n][key]}
                                 for pos, n in enumerate(have, 1)]
        out[f"sem_medicao_{key}"] = [n for n in names if n not in have]
    return out

def paired_tests(cfg: BaseConfig) -> Optional[Dict]:
    reads = [d for d in _read_all("Metricas", cfg) if d.get("dataset") == cfg.dataset]
    by_metric: Dict[str, Dict[str, Dict[str, float]]] = {}
    for metric in cfg.paired_metrics:
        per_model = {}
        for data in reads:
            if metric in data.get("metricas", {}):
                values = [np.nan if v is None else float(v) for v in data["metricas"][metric]]
                per_model[data["modelo"]] = dict(zip(data["query_ids"], values))
        if len(per_model) >= 2:
            by_metric[metric] = per_model
    if not by_metric:
        say(f"Testes pareados: menos de 2 modelos com resultados em {cfg.dataset}; rode ao menos dois modelos.")
        return None

    primary = cfg.primary_metric
    by_metric_results: Dict[str, Dict] = {}
    primary_names: List[str] = []
    primary_means = np.array([])
    for metric in sorted(by_metric, key=lambda m: m != primary):
        out = _paired_metric_tests(cfg, by_metric[metric])
        if out is None:
            continue
        result, names, means = out
        by_metric_results[metric] = {"papel": "principal" if metric == primary else "exploratoria", "modelos": names, **result}
        if metric == primary:
            primary_names, primary_means = names, means
    if primary not in by_metric_results:
        return None

    resources = {d["configuracao"]["model_title"]: d.get("recursos") or {} for d in _read_all("Resultados", cfg)}
    out_dir = os.path.join("resultados", f"comparacao_{cfg.dataset}")
    os.makedirs(out_dir, exist_ok=True)
    cmp_plot = save_comparison_plot(cfg, primary_names, primary_means, resources, out_dir, metric_label=primary)
    say(f"Grafico comparativo salvo em: {cmp_plot}")
    out_path = os.path.join(out_dir, f"Testes pareados - {cfg.dataset}.json")
    save_json({"dataset": cfg.dataset,
               "metrica_principal": primary,
               "hipotese_principal": {
                   "metrica": primary,
                   "descricao": (f"Unica hipotese confirmatoria: H0 = nao ha diferenca na media de {primary} entre cada par de "
                                 "modelos (teste pareado bilateral, Holm-Bonferroni sobre os pares)."),},
               "metricas_exploratorias": [m for m in by_metric_results if m != primary],
               "metricas_testadas": list(by_metric_results),
               "bootstrap_resamples": cfg.bootstrap_resamples,
               "permutacao_resamples": cfg.permutation_resamples,
               "testes": ["bootstrap pareado (IC95 e p)", "permutacao pareada com inversao de sinais (p)",
                          "tamanho de efeito d_z de Cohen para dados pareados"],
               "correcao_multiplos_testes": ("Holm-Bonferroni por teste e por metrica (familia = pares de modelos); so a metrica "
                                             "principal e confirmatoria, as demais sao exploratorias (sem correcao entre metricas)"),
               "convencoes": {"desvio_padrao": "amostral (ddof=1)", "d_z": "media das diferencas / desvio padrao amostral (ddof=1) das diferencas"},
               "resultados_por_metrica": by_metric_results,
               **_resource_rankings(primary_names, resources)}, out_path, ndigits=6)
    say(f"Testes pareados salvos em: {out_path}")
    return by_metric_results

def _all_k_values(cfg: BaseConfig) -> List[int]:
    ks = set(cfg.k_metrics)
    for m in cfg.paired_metrics:
        tail = m.rsplit("_", 1)[-1]
        if tail.isdigit():
            ks.add(int(tail))
    return sorted(ks)

def run_experiment(cfg: BaseConfig, retrieve: Callable[[Corpus, Queries, BaseConfig], RetrieveOutput],) -> Dict:
    set_seed(cfg.seed)
    output_dir = cfg.output_dir
    os.makedirs(output_dir, exist_ok=True)
    k_values = _all_k_values(cfg)
    corpus, queries, qrels = load_data(cfg)
    json_path = os.path.join(output_dir, f"Resultados {cfg.model_title} - {cfg.dataset}.json")
    extra_metadata: Dict[str, Any] = {}

    say("Corpus e queries preparados.")
    say(f"IDs em comum entre queries e corpus: {len(set(queries) & set(corpus))} "
        f"(ignore_self_retrieval={cfg.ignore_self_retrieval}).")

    if cfg.recompute_from_run:
        existing_run = _find_run_path(output_dir, cfg.model_title, cfg.dataset)
        if existing_run is None:
            raise FileNotFoundError(f"recompute_from_run=True, mas nenhum arquivo Run encontrado em {output_dir}.")
        results = normalize_results(load_run(existing_run, list(queries.keys())), cfg.top_k, cfg.ignore_self_retrieval)
        run_path = save_run(results, cfg, output_dir)
        say(f"Resultados carregados do Run file: {run_path}")
        resources: Dict[str, Any] = {"recalculado_de_run": True}
        if os.path.exists(json_path):
            with open(json_path, encoding="utf-8") as f:
                prev = json.load(f)
            prev_resources = prev.get("recursos")
            if isinstance(prev_resources, dict):
                resources = {**prev_resources, "recalculado_de_run": True}
            prev_meta = (prev.get("configuracao") or {}).get("model_metadata")
            if isinstance(prev_meta, dict):
                extra_metadata.update(prev_meta)
    else:
        cuda = torch is not None and torch.cuda.is_available()
        warmup_device()
        gc.collect()
        if torch is not None:
            torch.manual_seed(cfg.seed)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ram_monitor = PeakRamMonitor()
        ram_monitor.start()

        t_start = time.perf_counter()
        raw_out = retrieve(corpus, queries, cfg)
        _cuda_sync()
        elapsed = time.perf_counter() - t_start
        gpu_peak_mb = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        gpu_reserved_mb = torch.cuda.max_memory_reserved() / 2**20 if cuda else None
        ram_peak_mb = ram_monitor.stop()

        index_mb = None
        if isinstance(raw_out, tuple):
            raw_results, returned_meta = raw_out
            returned_meta = dict(returned_meta)
            index_mb = returned_meta.pop("tamanho_indice_mb", None)
            extra_metadata.update(returned_meta)
        else:
            raw_results = raw_out

        index_file = os.path.join(output_dir, "index_tokens.f16")
        if os.path.exists(index_file):
            try:
                os.remove(index_file)
            except OSError as exc:
                log.warning("Nao foi possivel remover o arquivo de indice %s: %s", index_file, exc)

        results = normalize_results(raw_results, cfg.top_k, cfg.ignore_self_retrieval)
        run_path = save_run(results, cfg, output_dir)
        say(f"Run file salvo em: {run_path}")

        resources = {
            "tempo_total": format_duration(elapsed),
            "tempo_total_segundos": elapsed,
            "memoria_gpu_pico_mb": gpu_peak_mb,
            "memoria_gpu_reservada_pico_mb": gpu_reserved_mb,
            "memoria_ram_pico_mb": ram_peak_mb,
            "memoria_ram_rss_pico_mb": ram_monitor.peak_rss_bytes / 2**20 if psutil is not None else None,
            "memoria_ram_base_mb": ram_monitor.base_mb,
            "tamanho_indice_mb": index_mb,}

    per_query = per_query_metrics(qrels, results, k_values)
    metrics = summarize_metrics(per_query, cfg.k_metrics, cfg.bootstrap_resamples, cfg.seed)
    pr_curve = compute_pr_curve(qrels, results, cfg.top_k)
    say("Metricas principais calculadas.")
    literature = compare_with_literature(cfg, metrics)
    if literature is not None:
        say(f"NDCG@10 obtido {literature['ndcg_cut_10_obtido']:.3f} vs publicado {literature['ndcg_cut_10_publicado']:.3f} "
            f"({literature['fonte']}); publicado dentro do IC95: {literature['publicado_dentro_do_ic95']}.")

    table = per_query_table(per_query, cfg.paired_metrics)
    per_query_path = os.path.join(output_dir, f"Metricas {cfg.model_title} - {cfg.dataset}.json")
    save_json({"modelo": cfg.model_title, "dataset": cfg.dataset, **table}, per_query_path, ndigits=6)
    say(f"Metrica por query salva em: {per_query_path}")

    say(f"Grafico de metricas salvo em: {save_metric_plot(metrics, cfg, output_dir)}")
    say(f"Grafico de Precisao e Recall salvo em: {save_precision_recall_plot(pr_curve, cfg, output_dir)}")
    say(f"Curva Precisao-Recall salva em: {save_precision_recall_curve_plot(pr_curve, cfg, output_dir)}")
    say("Graficos finalizados.")

    cfg_dict = asdict(cfg)
    cfg_dict["model_metadata"] = {**cfg_dict.get("model_metadata", {}), **extra_metadata}

    output_data = {
        "configuracao": {
            **cfg_dict,
            "total_documentos": len(corpus),
            "total_queries": len(queries),},
        "metricas": metrics,
        "curva_precisao_recall": {
            "colunas": ["k", "precisao", "recall"],
            "pontos": [
                [k, p, r]
                for k, p, r in zip(pr_curve["k"], pr_curve["precisao"], pr_curve["recall"])],},
        "recursos": resources,
        "comparacao_literatura": literature,
        "convencoes": {"desvio_padrao": "amostral (ddof=1)"},
        "execucao": {
            "ambiente": collect_environment(),
            "arquivo_run": run_path,},}

    say("Exportando resultados...")
    save_json(output_data, json_path, ndigits=6)
    say(f"Resultados salvos em: {json_path}")

    qual_path = build_comparative_qualitative(cfg, corpus, queries, qrels)
    if qual_path is not None:
        say(f"Analise qualitativa comparativa salva em: {qual_path}")

    paired_tests(cfg)
    return output_data

def encode(model: Any, texts: List[str], cfg: BaseConfig, max_len: int) -> torch.Tensor: # type: ignore
    model.max_seq_length = max_len
    if not texts:
        return torch.empty((0, 0), dtype=torch.float16)

    use_amp = amp_enabled(cfg, model.device)
    kwargs = dict(
        convert_to_tensor=True,
        batch_size=cfg.batch_size,
        normalize_embeddings=cfg.normalize_embeddings,
        show_progress_bar=False,)

    order = np.argsort([-len(t) for t in texts], kind="stable")
    total_batches = math.ceil(len(texts) / cfg.batch_size)
    macro_size = cfg.batch_size

    def run(amp: bool) -> torch.Tensor: # type: ignore
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp else contextlib.nullcontext()
        out = None
        with ctx, tqdm(total=total_batches, desc="Lotes") as pbar:
            for i in range(0, len(texts), macro_size):
                idx = order[i : i + macro_size]
                emb = model.encode([texts[j] for j in idx], **kwargs).float().cpu()
                if out is None:
                    out = torch.empty((len(texts), emb.shape[1]), dtype=torch.float16)
                out[torch.from_numpy(idx)] = emb.half()
                pbar.update(math.ceil(len(idx) / cfg.batch_size))
        print()
        return out

    embeddings = run(use_amp)
    if use_amp and not torch.isfinite(embeddings).all():
        log.warning("NaN/inf nos embeddings (float16). Recodificando em float32...")
        embeddings = run(False)
    return embeddings

def chunked_search(query_emb, corpus_emb, k, sim_fn, device, q_batch, chunk):
    n_q, n_c = query_emb.shape[0], corpus_emb.shape[0]
    k = min(k, n_c)
    best_s = torch.full((n_q, k), float("-inf"))
    best_i = torch.zeros((n_q, k), dtype=torch.long)
    for c in tqdm(range(0, n_c, chunk), desc="Busca"):
        block = corpus_emb[c : c + chunk].to(device, dtype=torch.float32)
        for q in range(0, n_q, q_batch):
            qb = query_emb[q : q + q_batch].to(device, dtype=torch.float32)
            cs, ci = sim_fn(qb, block).topk(min(k, block.shape[0]), dim=1)
            ms = torch.cat([best_s[q : q + q_batch].to(device), cs], dim=1)
            mi = torch.cat([best_i[q : q + q_batch].to(device), ci + c], dim=1)
            ts, pos = ms.topk(k, dim=1)
            best_s[q : q + q_batch] = ts.cpu()
            best_i[q : q + q_batch] = mi.gather(1, pos).cpu()
        del block
    print()
    return best_s, best_i

def dense_search(model: Any, corpus: Corpus, queries: Queries, cfg: DenseConfig, device: Any) -> Tuple[Results, Dict[str, Any]]:
    from sentence_transformers.util import cos_sim, dot_score
    corpus_ids = list(corpus)
    query_ids = list(queries)
    print("\n")
    corpus_emb = encode(model, build_corpus_texts(corpus), cfg, cfg.max_doc_len)
    say("Indexacao finalizada.")
    query_emb = encode(model, [queries[q] for q in query_ids], cfg, cfg.max_query_len)
    say("Queries vetorizadas.")
    sim_fn = {"dot": dot_score, "cos": cos_sim}[cfg.similarity]
    top_s, top_i = chunked_search(query_emb, corpus_emb, cfg.top_k + 1, sim_fn, device,
                                  cfg.search_query_batch, cfg.corpus_chunk_size)
    say("Buscas finalizadas.")
    results = {
        q_id: {corpus_ids[int(i)]: float(s) for s, i in zip(top_s[n].tolist(), top_i[n].tolist())}
        for n, q_id in enumerate(query_ids)}
    return results, {"tamanho_indice_mb": corpus_emb.numel() * corpus_emb.element_size() / 2**20}