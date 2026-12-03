import contextlib
import gc
import numpy as np
import os
import queue
import string
import threading
import torch
import torch.nn.functional as F

from dataclasses import dataclass
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from transformers import logging as hf_logging
from typing import List, Optional, Tuple

from Benchmark import (BaseConfig, Corpus, Queries, Results, RetrieveOutput, amp_enabled, announce_device,
    build_corpus_texts, log, max_query_len_for, pick_device, prefetch, run_experiment, say,)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
hf_logging.set_verbosity_error()

SEARCH_EFFICIENCY = {
    "scifact": (16, 2048),
    "arguana": (4, 1024),
    "nfcorpus": (32, 2048),
    "dbpedia-entity": (32, 2048),}

@dataclass
class Config(BaseConfig):
    model_name: str = "colbert-ir/colbertv2.0"
    model_label: str = "colbert"
    model_title: str = "ColBERT"
    batch_size: int = 128
    query_batch_size: int = 64
    search_query_batch: Optional[int] = None
    corpus_chunk_size: Optional[int] = None
    max_query_len: Optional[int] = None
    max_doc_len: int = 512
    query_attend_to_mask_tokens: bool = False
    fp16: bool = True
    attn_implementation: str = "sdpa"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_query_len is None:
            self.max_query_len = max_query_len_for(self.dataset)
        default_batch, default_chunk = SEARCH_EFFICIENCY.get(self.dataset, (32, 2048))
        if self.search_query_batch is None:
            self.search_query_batch = default_batch
        if self.corpus_chunk_size is None:
            self.corpus_chunk_size = default_chunk

def _maybe_pin(tensor: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return tensor
    try:
        return tensor.pin_memory()
    except RuntimeError:
        return tensor

def load_projection_weight(model_name: str) -> torch.Tensor:
    try:
        path = hf_hub_download(repo_id=model_name, filename="model.safetensors")
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor("linear.weight")
    except Exception:
        path = hf_hub_download(repo_id=model_name, filename="pytorch_model.bin")
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(path, map_location="cpu")
        if "linear.weight" not in state:
            candidates = [k for k in state if "linear" in k]
            raise KeyError(f"'linear.weight' nao encontrado em {model_name}. Chaves parecidas: {candidates}")
        return state["linear.weight"]

class ColBERTEncoder:
    def __init__(self, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.use_amp = amp_enabled(cfg, device)
        self.pin = device.type == "cuda"

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        try:
            self.model = AutoModel.from_pretrained(
                cfg.model_name, attn_implementation=cfg.attn_implementation
            ).float().to(device).eval()
        except Exception:
            self.model = AutoModel.from_pretrained(
                cfg.model_name, attn_implementation="eager"
            ).float().to(device).eval()

        weight = load_projection_weight(cfg.model_name)
        if weight.shape[1] != self.model.config.hidden_size:
            raise ValueError(
                f"Projecao {tuple(weight.shape)} incompativel com hidden_size={self.model.config.hidden_size}.")
        self.dim = int(weight.shape[0])
        self.projection = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(weight.float())
        self.projection = self.projection.to(device).eval()

        tok = self.tokenizer
        self.q_marker_id = tok.convert_tokens_to_ids("[unused0]")
        self.d_marker_id = tok.convert_tokens_to_ids("[unused1]")
        if tok.unk_token_id in (self.q_marker_id, self.d_marker_id):
            raise ValueError("Tokenizer sem [unused0]/[unused1]: marcadores [Q]/[D] indisponiveis.")
        self.pad_id = tok.pad_token_id
        self.mask_id = tok.mask_token_id

        skip = set()
        for symbol in string.punctuation:
            for s in (symbol, " " + symbol):
                ids = tok.encode(s, add_special_tokens=False)
                if ids:
                    skip.add(ids[0])
        self.skiplist = torch.tensor(sorted(skip), dtype=torch.long, device=device)

    def tokenize_queries(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            [". " + t for t in texts],
            padding="max_length",
            truncation=True,
            max_length=self.cfg.max_query_len,
            return_tensors="pt",)
        ids, attn = enc["input_ids"], enc["attention_mask"]
        ids[:, 1] = self.q_marker_id
        ids[ids == self.pad_id] = self.mask_id
        if self.cfg.query_attend_to_mask_tokens:
            attn[ids == self.mask_id] = 1
        return _maybe_pin(ids, self.pin), _maybe_pin(attn, self.pin)

    def tokenize_docs(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            [". " + t for t in texts],
            padding="longest",
            truncation=True,
            max_length=self.cfg.max_doc_len,
            return_tensors="pt",)
        ids, attn = enc["input_ids"], enc["attention_mask"]
        ids[:, 1] = self.d_marker_id
        return _maybe_pin(ids, self.pin), _maybe_pin(attn, self.pin)

    def _forward(self, ids: torch.Tensor, attn: torch.Tensor, amp: bool) -> torch.Tensor:
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if amp else contextlib.nullcontext())
        with ctx:
            hidden = self.model(input_ids=ids, attention_mask=attn).last_hidden_state
            emb = self.projection(hidden)
        return F.normalize(emb.float(), p=2, dim=-1)

    @torch.inference_mode()
    def embed(self, ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, non_blocking=True)
        attn = attn.to(self.device, non_blocking=True)
        emb = self._forward(ids, attn, self.use_amp)
        if self.use_amp and not torch.isfinite(emb).all():
            log.warning("NaN/inf nos embeddings (float16). Recodificando lote em float32...")
            emb = self._forward(ids, attn, False)
        return emb

    @torch.inference_mode()
    def embed_docs(self, ids: torch.Tensor, attn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = ids.to(self.device, non_blocking=True)
        attn = attn.to(self.device, non_blocking=True)
        valid = attn.bool() & ~torch.isin(ids, self.skiplist)
        emb = self._forward(ids, attn, self.use_amp)
        flat_emb = emb[valid]
        if self.use_amp and not torch.isfinite(flat_emb).all():
            log.warning("NaN/inf nos embeddings (float16). Recodificando lote em float32...")
            emb = self._forward(ids, attn, False)
            flat_emb = emb[valid]
        return flat_emb.half(), valid.sum(dim=1, dtype=torch.int32)

    @torch.inference_mode()
    def encode_queries(self, texts: List[str], batch_size: int) -> torch.Tensor:
        if not texts:
            return torch.empty((0, self.cfg.max_query_len or 0, self.dim), dtype=torch.float16)

        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        out = []
        for ids, attn in prefetch(batches, self.tokenize_queries, maxsize=4):
            out.append(self.embed(ids, attn).half().cpu())
        print()
        return torch.cat(out)

def build_model(cfg: Config, device: torch.device) -> ColBERTEncoder:
    return ColBERTEncoder(cfg, device)

@dataclass
class ColBERTIndex:
    tokens: np.ndarray
    doclens: np.ndarray
    offsets: np.ndarray
    order: np.ndarray
    path: str

    @property
    def n_docs(self) -> int:
        return int(self.doclens.size)

    @property
    def n_tokens(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def dim(self) -> int:
        return int(self.tokens.shape[1])

    @property
    def size_mb(self) -> float:
        return self.tokens.size * self.tokens.itemsize / (1024 ** 2)

def build_index(encoder: ColBERTEncoder, texts: List[str], cfg: Config, output_dir: str) -> ColBERTIndex:
    n = len(texts)
    char_len = np.fromiter((len(t) for t in texts), dtype=np.int64, count=n)
    order = np.argsort(-char_len, kind="stable")
    doclens = np.zeros(n, dtype=np.int32)
    path = os.path.join(output_dir, "index_tokens.f16")

    starts = list(range(0, n, cfg.batch_size))
    batches = [[texts[i] for i in order[s : s + cfg.batch_size]] for s in starts]

    write_queue: "queue.Queue[Optional[Tuple[int, torch.Tensor, torch.Tensor]]]" = queue.Queue(maxsize=4)
    stop_event = threading.Event()
    write_errors: List[BaseException] = []

    def writer() -> None:
        try:
            with open(path, "wb", buffering=8 * 1024 * 1024) as f:
                while True:
                    item = write_queue.get()
                    if item is None:
                        break
                    start, flat_emb_cpu, doclens_cpu = item
                    f.write(flat_emb_cpu.numpy().tobytes())
                    doclens[start : start + doclens_cpu.shape[0]] = doclens_cpu.numpy()
        except BaseException as exc:
            write_errors.append(exc)
            stop_event.set()
            while not write_queue.empty():
                try:
                    write_queue.get_nowait()
                except queue.Empty:
                    break

    writer_thread = threading.Thread(target=writer, daemon=True)
    writer_thread.start()

    try:
        for start, (ids, attn) in zip(starts, prefetch(batches, encoder.tokenize_docs, maxsize=4)):
            if stop_event.is_set():
                break
            flat_emb, batch_doclens = encoder.embed_docs(ids, attn)
            flat_emb_cpu = flat_emb.cpu()
            doclens_cpu = batch_doclens.cpu()
            while not stop_event.is_set():
                try:
                    write_queue.put((start, flat_emb_cpu, doclens_cpu), timeout=0.1)
                    break
                except queue.Full:
                    continue
        print()
    finally:
        while True:
            try:
                write_queue.put(None, timeout=0.1)
                break
            except queue.Full:
                try:
                    write_queue.get_nowait()
                except queue.Empty:
                    pass
        writer_thread.join()

    if write_errors:
        raise write_errors[0]

    total = int(doclens.sum())
    if total == 0:
        raise RuntimeError("Indice vazio: nenhum token valido foi gerado.")
    tokens = np.memmap(path, dtype=np.float16, mode="r", shape=(total, encoder.dim))
    offsets = np.concatenate([[0], np.cumsum(doclens, dtype=np.int64)])
    return ColBERTIndex(tokens=tokens, doclens=doclens, offsets=offsets, order=order, path=path)

@torch.inference_mode()
def maxsim_search(
    query_emb: torch.Tensor,
    index: ColBERTIndex,
    cfg: Config,
    device: torch.device,) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.float16 if amp_enabled(cfg, device) else torch.float32
    q_all = query_emb.to(device=device, dtype=dtype)
    n_q, l_q, dim = q_all.shape
    n_docs = index.n_docs
    k = min(cfg.top_k + 1, n_docs)

    best_scores = torch.full((n_q, k), float("-inf"), device=device)
    best_ids = torch.full((n_q, k), -1, dtype=torch.long, device=device)

    for c_start in tqdm(range(0, n_docs, cfg.corpus_chunk_size), desc="Busca"):
        c_end = min(c_start + cfg.corpus_chunk_size, n_docs)
        n_c = c_end - c_start

        tok = torch.from_numpy(np.array(index.tokens[index.offsets[c_start] : index.offsets[c_end]]))
        tok = tok.to(device=device, dtype=dtype)
        lens = torch.from_numpy(index.doclens[c_start:c_end].astype(np.int64)).to(device)
        l_d = int(lens.max().item())

        doc_mask = torch.arange(l_d, device=device)[None, :] < lens[:, None]
        padded = torch.zeros(n_c, l_d, dim, device=device, dtype=dtype)
        padded[doc_mask] = tok
        d_flat = padded.reshape(n_c * l_d, dim)
        pad_mask = (~doc_mask)[None, None]

        for q_start in range(0, n_q, cfg.search_query_batch):
            q = q_all[q_start : q_start + cfg.search_query_batch]
            b = q.shape[0]

            sim = torch.matmul(q.reshape(b * l_q, dim), d_flat.t()).view(b, l_q, n_c, l_d)
            sim.masked_fill_(pad_mask, float("-inf"))
            scores = sim.max(dim=3).values.float().sum(dim=1)
            del sim

            cs, ci = scores.topk(min(k, n_c), dim=1)
            ci = ci + c_start
            merged_s = torch.cat([best_scores[q_start : q_start + b], cs], dim=1)
            merged_i = torch.cat([best_ids[q_start : q_start + b], ci], dim=1)
            top_s, pos = merged_s.topk(k, dim=1)
            best_scores[q_start : q_start + b] = top_s
            best_ids[q_start : q_start + b] = merged_i.gather(1, pos)

        del tok, lens, doc_mask, padded, d_flat, pad_mask

    print()

    return best_ids.cpu(), best_scores.cpu()

def colbert_retrieve(corpus: Corpus, queries: Queries, cfg: Config) -> RetrieveOutput:
    device = pick_device()
    announce_device(device)
    encoder = build_model(cfg, device)
    corpus_ids = list(corpus)
    query_ids = list(queries)
    print("\n")
    index = build_index(encoder, build_corpus_texts(corpus), cfg, cfg.output_dir)
    say("Indexacao finalizada.")
    query_emb = encoder.encode_queries([queries[q] for q in query_ids], cfg.query_batch_size)
    say("Queries vetorizadas.")
    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    top_ids, top_scores = maxsim_search(query_emb, index, cfg, device)
    say("Buscas finalizadas.")

    results: Results = {}
    for q_idx, q_id in enumerate(query_ids):
        results[q_id] = {
            corpus_ids[int(index.order[int(i)])]: float(s)
            for i, s in zip(top_ids[q_idx].tolist(), top_scores[q_idx].tolist())
            if i >= 0}
    return results, {"tamanho_indice_mb": os.path.getsize(index.path) / 2**20}

if __name__ == "__main__":
    run_experiment(Config(), colbert_retrieve)