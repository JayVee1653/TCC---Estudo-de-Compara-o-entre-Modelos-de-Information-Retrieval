# Requisitos de Ambiente e Instalação

Este documento especifica os requisitos de software, bibliotecas e hardware necessários para executar os experimentos de recuperação de informação presentes neste repositório.

---

## 1. Requisitos de Sistema e Python

* **Versão do Python:** Python `3.10` ou superior (recomendado `3.10` ou `3.11`).
* **Sistema Operacional:** Linux, Windows ou macOS.
---

## 2. Requisitos de Hardware

* **GPU:** compatível com **CUDA** (NVIDIA) ou **ROCm/HIP** (AMD) para os modelos neurais.
* **Memória RAM e Armazenamento:**
  * Mínimo recomendado de **16 GB de RAM** (especialmente para datasets maiores do BEIR, como o `dbpedia-entity`, onde o corpus possui milhões de documentos).
  * Espaço livre em disco para o download automático dos datasets do BEIR (pasta `datasets/`), checkpoints do Hugging Face e arquivos temporários de índice (como o `index_tokens.f16` gerado pelo `ColBERT.py`).

---

## 3. Dependências e Bibliotecas Python

* `beir`
* `pytrec-eval`
* `scikit-learn`
* `nltk`
* `torch`
* `transformers`
* `sentence-transformers`
* `huggingface-hub`
* `safetensors`
* `numpy`
* `scipy`
* `matplotlib`
* `tqdm`
* `psutil`

---

## 4. Configuração Adicional

* **Token do Hugging Face (`HF_TOKEN`):** Caso utilize modelos privados ou enfrente limites de taxa de download (*rate limit*) da API do Hugging Face, configure a variável de ambiente `HF_TOKEN` no seu sistema antes de rodar os scripts.