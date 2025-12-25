import os
import logging
import json
import time
import threading
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from google.api_core.exceptions import ResourceExhausted

import os, json
from groq import Groq

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_JSON = os.getenv("GROQ_MODEL_JSON", "llama-3.1-8b-instant")
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2048"))

VECTOR_DIR = "vectorstore"         
INDEX_NAME = "notes_index"         

# Global per-user daily limit (independent of model)
USER_GLOBAL_LIMIT = int(os.getenv("USER_DAILY_LIMIT", "20"))

# Quota storage (per-user, per-model, per-day)
_QM_LOCK = threading.Lock()
_QM_PATH = Path("data") / "quota"
_QM_PATH.mkdir(parents=True, exist_ok=True)


#  Logging 

def get_logger(name: str = "unisync"):
    """
    Create a process-wide logger with pretty timestamps.
    Prevent double logging under Flask by disabling propagation.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  
    return logger


#Embeddings

def load_embeddings():
    """
    Create a CPU HuggingFace embedder. Reads model/batch from env:
      - EMBED_MODEL (default: sentence-transformers/all-MiniLM-L6-v2)
      - EMBED_BATCH (default: 8)
    """
    model = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    batch = int(os.getenv("EMBED_BATCH", "8"))
    return HuggingFaceEmbeddings(
        model_name=model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": batch, "normalize_embeddings": True},
    )


# Quota: helpers

def _utc_midnight_epoch(now=None) -> int:
    """Return epoch for next UTC midnight; used to reset counters daily."""
    now = int(now or time.time())
    return (now // 86400 + 1) * 86400


def _qfile(user_id: str) -> Path:
    return _QM_PATH / f"quota_{user_id}.json"


def quota_get(user_id: str) -> dict:
    p = _qfile(user_id)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {"reset": _utc_midnight_epoch(), "models": {}, "all_models": 0}


def quota_save(user_id: str, data: dict) -> None:
    _qfile(user_id).write_text(json.dumps(data))


#Quota: global (all models)

def user_global_ok_and_bump(user_id: str) -> bool:
    """
    One counter for ALL models combined, per user, per day.
    If under limit, bump and return True; else False.
    """
    with _QM_LOCK:
        q = quota_get(user_id)
        now = int(time.time())
        if now > q.get("reset", 0):
            q = {"reset": _utc_midnight_epoch(now), "models": {}, "all_models": 0}

        used = int(q.get("all_models", 0))
        if used >= USER_GLOBAL_LIMIT:
            quota_save(user_id, q)
            return False

        q["all_models"] = used + 1
        quota_save(user_id, q)
        return True


def get_user_quota_status(user_id: str) -> dict:
    """
    For UI: how many calls left today (global + per model).
    Per-model limits taken from:
      - GENAI_DAILY_LIMIT_PRIMARY (default 50)
      - GENAI_DAILY_LIMIT_BACKUP (default 50)
    """
    q = quota_get(user_id)
    remaining_global = max(USER_GLOBAL_LIMIT - int(q.get("all_models", 0)), 0)
    per_model_out = {}
    primary_model = os.getenv("GENAI_MODEL_PRIMARY", "gemini-1.5-flash")

    for model, used in (q.get("models") or {}).items():
        env_name = "GENAI_DAILY_LIMIT_PRIMARY" if model == primary_model else "GENAI_DAILY_LIMIT_BACKUP"
        limit = int(os.getenv(env_name, "50"))
        per_model_out[model] = max(limit - int(used), 0)

    return {
        "resets_at_epoch_utc": q.get("reset"),
        "remaining_global": remaining_global,
        "remaining_per_model": per_model_out,
    }


#Quota: per-model

def quota_ok_and_bump(user_id: str, model: str) -> bool:
    """
    Return True if we can use this model for this user today; if so, bump count.
    Uses:
      - GENAI_DAILY_LIMIT_PRIMARY (default 50)
      - GENAI_DAILY_LIMIT_BACKUP  (default 50)
    Simple version: 'spend' before the API call. (If you want to spend on success only,
    split into quota_can_use + quota_bump and call after a successful response.)
    """
    primary_env_name = "GENAI_MODEL_PRIMARY"
    primary_default = "gemini-1.5-flash"
    limit_env = "GENAI_DAILY_LIMIT_PRIMARY" if model == os.getenv(primary_env_name, primary_default) \
        else "GENAI_DAILY_LIMIT_BACKUP"
    per_model_limit = int(os.getenv(limit_env, "50"))

    with _QM_LOCK:
        q = quota_get(user_id)
        now = int(time.time())
        if now > q.get("reset", 0):
            q = {"reset": _utc_midnight_epoch(now), "models": {}, "all_models": 0}

        used = int(q["models"].get(model, 0))
        if used >= per_model_limit:
            quota_save(user_id, q)
            return False

        q["models"][model] = used + 1
        quota_save(user_id, q)
        return True


#Gemini helpers

def _unwrap_text(resp) -> str:
    """
    Extract plain text from a google-genai response across common shapes.
    """
    txt = (getattr(resp, "text", None) or "").strip()
    if not txt and hasattr(resp, "candidates"):
        try:
            parts = resp.candidates[0].content.parts
            txt = "".join(getattr(p, "text", "") for p in parts).strip()
        except Exception:
            pass
    return txt

from google.api_core.exceptions import ResourceExhausted

def call_gemini_with_rotation(genai_client, prompt: str, user_id: str):
    primary = os.getenv("GENAI_MODEL_PRIMARY", "gemini-2.5-flash")
    backup  = os.getenv("GENAI_MODEL_BACKUP",  "gemini-2.0-flash")

    if quota_ok_and_bump(user_id, primary):
        try:
            resp = genai_client.models.generate_content(model=primary, contents=prompt)
            return _unwrap_text(resp), primary
        except ResourceExhausted:
            pass
    if backup and quota_ok_and_bump(user_id, backup):
        resp = genai_client.models.generate_content(model=backup, contents=prompt)
        return _unwrap_text(resp), backup
    raise ResourceExhausted("Both models exhausted for today. comeback tomorrow!")

# groq
_groq_client = None

def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client 

def groq_json_call(prompt: str, system_prompt: str = "") -> dict:
    """
    Call Groq in JSON mode. Returns a Python dict.
    Assumes `prompt` already includes the JSON instructions/schema.
    """
    if not GROQ_API_KEY:
        return {
            "title": "Missing API key",
            "answer": "Set GROQ_API_KEY in your environment.",
            "key_points": [],
            "citations": [],
            "study_tip": "",
        }

    client = get_groq_client()

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": prompt})

    chat = client.chat.completions.create(
        model=GROQ_MODEL_JSON,
        messages=messages,
        response_format={"type": "json_object"},  # JSON mode
        temperature=0.2,
        max_tokens=GROQ_MAX_TOKENS,
    )

    content = (chat.choices[0].message.content or "").strip()
    try:
        return json.loads(content)
    except Exception:

        return {
            "title": "Parse error",
            "answer": content or "Model did not return valid JSON.",
            "key_points": [],
            "citations": [],
            "study_tip": "",
        }


def ensure_vector_dir():
    os.makedirs(VECTOR_DIR, exist_ok=True)
    return VECTOR_DIR


def save_faiss_index(texts, metadatas=None):
    """
    Simple helper to create a single shared index at vectorstore/notes_index.
    (Your per-user indices are created in ingestion.py and saved elsewhere.)
    """
    embeddings = load_embeddings()
    ensure_vector_dir()
    db = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)
    db.save_local(os.path.join(VECTOR_DIR, INDEX_NAME))
    return db


def load_faiss_index():
    """
    Load the shared index at vectorstore/notes_index.
    For per-user indices, use FAISS.load_local with the user-specific folder path saved in manifest.
    """
    embeddings = load_embeddings()
    path = os.path.join(VECTOR_DIR, INDEX_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"FAISS index not found at {path}")
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
