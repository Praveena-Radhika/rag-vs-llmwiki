"""
common.py
Shared helpers for the RAG-vs-WikiLLM mini project.
Keeping all the "plumbing" here means the notebooks only contain the
logic that actually differs between the two pipelines, which is what
you want to be able to explain clearly.
"""

import os
import json
import glob
import ollama

#config
GEN_MODEL = "llama3.1:8b"          
EMBED_MODEL = "nomic-embed-text"   

DATA_DIR = os.path.join(os.path.dirname(__file__), "extracted")
STORE_DIR = os.path.join(os.path.dirname(__file__), "store")
os.makedirs(STORE_DIR, exist_ok=True)

DOCS_PER_FOLDER = 5  

# data load
def load_sampled_docs(data_dir: str = DATA_DIR, per_folder: int = DOCS_PER_FOLDER) -> dict:
    """
    Walks each subfolder of data_dir (e.g. extracted/Fusion_GDA, extracted/Horizon_GDA,
    extracted/Merlin_GDA), takes the first `per_folder` .txt/.md files, and returns:
        { doc_id: {"folder": str, "filename": str, "text": str} }
    doc_id looks like 'Fusion_GDA__report1' so you can always trace an
    answer back to its source folder + file.

    Expects PDFs to already be converted to .txt by 00_extract_pdfs.ipynb.
    """
    docs = {}
    folders = sorted(
        f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))
    )
    for folder in folders:
        folder_path = os.path.join(data_dir, folder)
        files = sorted(
            glob.glob(os.path.join(folder_path, "*.txt"))
            + glob.glob(os.path.join(folder_path, "*.md"))
        )[:per_folder]

        for fpath in files:
            fname = os.path.basename(fpath)
            doc_id = f"{folder}__{os.path.splitext(fname)[0]}"
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                docs[doc_id] = {"folder": folder, "filename": fname, "text": f.read()}

    return docs


# chunking
def chunk_text(text: str, chunk_size: int = 1024, overlap: int = 20) -> list[str]:
    """Simple fixed-size sliding window chunker, same params as the reference repo."""
    chunks = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(text), step):
        chunk = text[i : i + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


# ollama wrapper
def embed(text: str) -> list[float]:
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return resp["embedding"]


def generate(prompt: str, model: str = GEN_MODEL) -> dict:
    """
    Returns the full ollama response dict so callers can read
    both `response` (text) and token counts (`prompt_eval_count`,
    `eval_count`) for the token-usage comparison in eval.
    """
    return ollama.generate(model=model, prompt=prompt)


def generate_text(prompt: str, model: str = GEN_MODEL) -> str:
    return generate(prompt, model)["response"].strip()


def total_tokens(ollama_response: dict) -> int:
    """prompt tokens + completion tokens, for the token-usage comparison."""
    return ollama_response.get("prompt_eval_count", 0) + ollama_response.get("eval_count", 0)


# Small JSON store helpers
def save_json(obj, filename: str):
    path = os.path.join(STORE_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return path


def load_json(filename: str):
    path = os.path.join(STORE_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
