# import os
# import shutil
# import io
# import fitz  
# from typing import List, Dict
# from werkzeug.utils import secure_filename
# from PIL import Image, UnidentifiedImageError

# # OCR (Tesseract)
# import pytesseract

# # Vector store + splitter
# from langchain_community.vectorstores import FAISS
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings

# from utils import get_logger, ensure_vector_dir
# logger = get_logger(__name__)

# # Config 
# TESSERACT_CMD = os.getenv("TESSERACT_CMD") 
# if TESSERACT_CMD:
#     pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# OCR_LANGS = os.getenv("OCR_LANGS", "eng")
# MIN_TEXT_CHARS = int(os.getenv("MIN_TEXT_CHARS", "50"))
# CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
# CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
# EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# ENABLE_TABLES = os.getenv("ENABLE_TABLES", "0") in ("1", "true", "True")
# ENABLE_IMAGE_EMBED = False

# #Helpers 
# def _vectorstore_path() -> str:
#     return os.path.join("vectorstore", "notes_index")

# def _load_index(path: str, embeddings):
#     if not os.path.isdir(path):
#         return None
#     try:
#         return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
#     except Exception as e:
#         logger.warning(f"Could not load FAISS index (will rebuild). Reason: {e}")
#         return None

# def _save_index(db: FAISS, path: str):
#     os.makedirs(path, exist_ok=True)
#     db.save_local(path)
#     logger.info(f"Saved FAISS index at {path}")

# #Extraction (text + OCR fallback)
# def _extract_pdf_text(path: str, max_ocr_pages: int = 5) -> List[Dict]:
#     pages: List[Dict] = []
#     try:
#         doc = fitz.open(path)
#     except Exception as e:
#         logger.error(f"Could not open PDF: {e}")
#         return []

#     ocr_used = 0
#     for i, page in enumerate(doc):
#         try:
#             page_text = page.get_text("text") or ""
#         except Exception:
#             page_text = ""

#         if len(page_text.strip()) < MIN_TEXT_CHARS and ocr_used < max_ocr_pages:
#             try:
#                 # Render at 2x scale for better OCR quality
#                 mat = fitz.Matrix(2, 2)
#                 pix = page.get_pixmap(matrix=mat, alpha=False)
#                 img = Image.open(io.BytesIO(pix.tobytes("png")))
#                 page_text = pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
#                 ocr_used += 1
#             except Exception as e:
#                 logger.warning(f"OCR failed on page {i}: {e}")

#         if page_text.strip():
#             pages.append({"page": i + 1, "text": page_text})

#     doc.close()
#     if ocr_used:
#         logger.info(f"OCR used on {ocr_used} page(s).")
#     return pages

# def _extract_image_text(path: str) -> str:
#     try:
#         img = Image.open(path)
#         return pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
#     except UnidentifiedImageError:
#         return ""
#     except Exception:
#         return ""

# def extract_text(file_path: str) -> List[Dict]:
#     ext = file_path.lower()
#     if ext.endswith(".pdf"):
#         return _extract_pdf_text(file_path)
#     elif ext.endswith((".png", ".jpg", ".jpeg")):
#         text = _extract_image_text(file_path)
#         return [{"page": 1, "text": text}]
#     else:
#         try:
#             with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
#                 return [{"page": 1, "text": f.read()}]
#         except Exception as e:
#             logger.error(f"Failed to read text file: {e}")
#             return []

# def extract_tables(_: str) -> List[Dict]:
#     # Disabled by default to avoid heavy dependencies (camelot/tabula/pdfplumber/Java/Ghostscript).
#     # Flip ENABLE_TABLES=1 in your .env and implement if/when you want it.
#     return []

# #Chunking
# def chunk_docs(pages: List[Dict]) -> List[Dict]:
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=CHUNK_SIZE,
#         chunk_overlap=CHUNK_OVERLAP,
#         separators=["\n\n", "\n", " ", ""],
#     )
#     chunks: List[Dict] = []
#     for entry in pages:
#         parts = splitter.split_text(entry["text"] or "")
#         for p in parts:
#             chunks.append({"page": entry["page"], "text": p})
#     return chunks

# #Embeddings (small + local)
# def _build_embedder():
#     emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
#     # quick probe
#     _ = emb.embed_query("ping")
#     logger.info(f"Embeddings: {EMBED_MODEL}")
#     return emb

# #  Main
# def process_file(file_path: str) -> bool:
#     """
#     Move file to uploads/, extract+chunk, embed, add to FAISS (text only).
#     Returns True on success. Raises on fatal errors.
#     """
#     uploads_dir = "uploads"
#     os.makedirs(uploads_dir, exist_ok=True)
#     original = os.path.basename(file_path)
#     safe_name = secure_filename(original) or f"file_{int(os.times().elapsed)}"
#     dest_path = os.path.join(uploads_dir, safe_name)

#     if os.path.abspath(file_path) != os.path.abspath(dest_path):
#         try:
#             shutil.move(file_path, dest_path)
#         except Exception as e:
#             logger.error(f"Failed to move file into uploads/: {e}")
#             raise

#     # Text extraction (plus optional tables)
#     pages = extract_text(dest_path)
#     if ENABLE_TABLES and dest_path.lower().endswith(".pdf"):
#         try:
#             pages.extend(extract_tables(dest_path))
#         except Exception as e:
#             logger.warning(f"Table extraction failed (skipped): {e}")

#     if not pages:
#         raise ValueError(f"No text extracted from {safe_name}")

#     chunks = chunk_docs(pages)
#     if not chunks:
#         raise ValueError(f"No chunks generated from {safe_name}")

#     embeddings = _build_embedder()

#     ensure_vector_dir()
#     path = _vectorstore_path()
#     db = _load_index(path, embeddings)

#     texts = [c["text"] for c in chunks]
#     metas = [{"source": dest_path, "page": c["page"]} for c in chunks]

#     if db is None:
#         db = FAISS.from_texts(texts, embedding=embeddings, metadatas=metas)
#     else:
#         db.add_texts(texts, metadatas=metas)

#     _save_index(db, path)
#     logger.info(f"Ingested {safe_name}: {len(chunks)} text chunks.")
#     return True


# ingestion.py  — per-user, per-doc vectorstores + manifest

# import os, time, hashlib, json
# from pathlib import Path
# from typing import List, Dict, Tuple

# from utils import get_logger
# from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings

# logger = get_logger(__name__)

# import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["BLIS_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"
# try:
#     import torch
#     torch.set_num_threads(1)
#     torch.set_num_interop_threads(1)
# except:
#     pass


# def extract_text(path: str) -> str:
#     # TODO: REPLACE with your actual extractor(s)
#     # e.g., try PDF (PyMuPDF), else TXT, else OCR for images.
#     # This stub assumes UTF-8 text file for brevity.
#     with open(path, "rb") as f:
#         raw = f.read()
#     try:
#         return raw.decode("utf-8", errors="ignore")
#     except Exception:
#         return ""

# def _chunk(text: str, chunk_size=900, overlap=150) -> List[str]:
#     text = (text or "").strip()
#     if not text:
#         return []
#     chunks, i, n = [], 0, len(text)
#     while i < n:
#         j = min(i + chunk_size, n)
#         chunks.append(text[i:j])
#         i = j - overlap
#         if i < 0: i = 0
#     return chunks

# #  per-user paths + manifest helpers 
# BASE_UPLOADS = Path("uploads")
# BASE_VS      = Path("vectorstore")
# BASE_DATA    = Path("data") / "users"

# def _doc_id_for(filename: str) -> str:
#     name = Path(filename).name
#     root = Path(name).stem
#     h = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
#     return f"{root}_{h}"

# def _user_dirs(user_id: str) -> Dict[str, Path]:
#     u = str(user_id)
#     up = BASE_UPLOADS / u
#     dv = BASE_VS / u / "docs"
#     md = BASE_DATA / u
#     up.mkdir(parents=True, exist_ok=True)
#     dv.mkdir(parents=True, exist_ok=True)
#     md.mkdir(parents=True, exist_ok=True)
#     return {"uploads": up, "docs": dv, "meta": md}

# def _manifest_path(user_id: str) -> Path:
#     return _user_dirs(user_id)["meta"] / "manifest.json"

# def _load_manifest(user_id: str) -> Dict:
#     mp = _manifest_path(user_id)
#     if mp.exists():
#         try:
#             return json.loads(mp.read_text())
#         except Exception:
#             pass
#     return {"active_doc_id": None, "docs": {}}

# def _save_manifest(user_id: str, manifest: Dict) -> None:
#     _manifest_path(user_id).write_text(json.dumps(manifest))

# #  main entry ----------------
# def process_file(file_path: str, user_id: str) -> Dict:
#     """
#     Ingest a file for a specific user:
#       - Move file under uploads/{user_id}/ (if not already there)
#       - Extract + chunk + embed with HF
#       - Save a FAISS index in vectorstore/{user_id}/docs/{doc_id}/
#       - Update manifest with doc metadata and set first doc as active
#     Returns: {"doc_id": ..., "index_path": ..., "filename": ...}
#     """
#     paths = _user_dirs(user_id)

#     # if the file is already under uploads/{user_id}, keep its path; else move it
#     src = Path(file_path).resolve()
#     if not str(src).startswith(str(paths["uploads"].resolve())):
#         dst = (paths["uploads"] / src.name).resolve()
#         if dst.exists():
#             # ensure uniqueness
#             ts = int(time.time() * 1000)
#             dst = paths["uploads"] / f"{dst.stem}_{ts}{dst.suffix}"
#         try:
#             src.replace(dst)
#             src = dst
#         except Exception:
#             # Windows cross-device fallback
#             import shutil
#             shutil.copy2(file_path, dst)
#             src = dst

#     filename = src.name
#     doc_id = _doc_id_for(filename)
#     index_dir = paths["docs"] / doc_id
#     index_dir.mkdir(parents=True, exist_ok=True)

#     # ---- extract + chunk
#     txt = extract_text(str(src))
#     chunks = _chunk(txt)
#     if not chunks:
#         raise ValueError("No text extracted from file; cannot index.")

#     # ---- embed + build FAISS (per-doc)
#     emb = HuggingFaceEmbeddings(model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
#     metadatas = [{"source": f"/uploads/{user_id}/{filename}", "doc_id": doc_id, "chunk": i} for i in range(len(chunks))]
#     db = FAISS.from_texts(chunks, embedding=emb, metadatas=metadatas)
#     db.save_local(str(index_dir))

#     # ---- update manifest
#     manifest = _load_manifest(user_id)
#     manifest["docs"][doc_id] = {
#         "filename": filename,
#         "index_path": str(index_dir.as_posix()),
#         "uploaded_at": int(time.time())
#     }
#     if not manifest.get("active_doc_id"):
#         manifest["active_doc_id"] = doc_id
#     _save_manifest(user_id, manifest)

#     logger.info(f"Ingested {filename} for user={user_id}: {len(chunks)} chunks → {index_dir}")
#     return {"doc_id": doc_id, "index_path": str(index_dir), "filename": filename}
# ingestion.py (fixed per-user version)

# import os, time, hashlib, json, io
# from pathlib import Path
# from typing import List, Dict

# from utils import get_logger
# from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings

# # --- Resource caps (good for Core i3) ---
# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# os.environ.setdefault("OMP_NUM_THREADS", "1")
# os.environ.setdefault("MKL_NUM_THREADS", "1")
# os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# os.environ.setdefault("BLIS_NUM_THREADS", "1")
# os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
# try:
#     import torch
#     torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))
#     torch.set_num_interop_threads(int(os.getenv("TORCH_INTEROP_THREADS", "1")))
# except Exception:
#     pass

# import fitz  # PyMuPDF
# from PIL import Image, UnidentifiedImageError

# # OCR (optional, only when needed)
# try:
#     import pytesseract
#     TESSERACT_PATH = os.getenv("TESSERACT_PATH")
#     if TESSERACT_PATH:
#         pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
# except Exception:
#     pytesseract = None

# logger = get_logger(__name__)

# # ---------- Config ----------
# OCR_LANGS        = os.getenv("OCR_LANGS", "eng")
# MIN_TEXT_CHARS   = int(os.getenv("MIN_TEXT_CHARS", "50"))
# CHUNK_SIZE       = int(os.getenv("CHUNK_SIZE", "800"))
# CHUNK_OVERLAP    = int(os.getenv("CHUNK_OVERLAP", "100"))
# EMBED_MODEL      = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# EMBED_BATCH      = int(os.getenv("EMBED_BATCH", "8"))
# MAX_PDF_PAGES    = int(os.getenv("MAX_PDF_PAGES", "150"))  # guard large PDFs

# BASE_UPLOADS = Path("uploads")
# BASE_VS      = Path("vectorstore")
# BASE_DATA    = Path("data") / "users"

# # ---------- Per-user paths / manifest ----------
# def _doc_id_for(filename: str) -> str:
#     name = Path(filename).name
#     root = Path(name).stem
#     h = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
#     return f"{root}_{h}"

# def _user_dirs(user_id: str) -> Dict[str, Path]:
#     u = str(user_id)
#     up = BASE_UPLOADS / u
#     dv = BASE_VS / u / "docs"
#     md = BASE_DATA / u
#     up.mkdir(parents=True, exist_ok=True)
#     dv.mkdir(parents=True, exist_ok=True)
#     md.mkdir(parents=True, exist_ok=True)
#     return {"uploads": up, "docs": dv, "meta": md}

# def _manifest_path(user_id: str) -> Path:
#     return _user_dirs(user_id)["meta"] / "manifest.json"

# def _load_manifest(user_id: str) -> Dict:
#     mp = _manifest_path(user_id)
#     if mp.exists():
#         try:
#             return json.loads(mp.read_text())
#         except Exception:
#             pass
#     return {"active_doc_id": None, "docs": {}}

# def _save_manifest(user_id: str, manifest: Dict) -> None:
#     _manifest_path(user_id).write_text(json.dumps(manifest))

# # ---------- Extraction (PDF/Text/Image with light OCR fallback) ----------
# def _extract_pdf_text(path: str, max_ocr_pages: int = 5) -> List[Dict]:
#     pages: List[Dict] = []
#     try:
#         with fitz.open(path) as doc:
#             page_cap = min(len(doc), MAX_PDF_PAGES) if MAX_PDF_PAGES > 0 else len(doc)
#             ocr_used = 0
#             for i in range(page_cap):
#                 page = doc[i]
#                 try:
#                     text = page.get_text("text") or ""
#                 except Exception:
#                     text = ""
#                 if len(text.strip()) < MIN_TEXT_CHARS and pytesseract and ocr_used < max_ocr_pages:
#                     try:
#                         mat = fitz.Matrix(2, 2)  # 2x render for better OCR
#                         pix = page.get_pixmap(matrix=mat, alpha=False)
#                         img = Image.open(io.BytesIO(pix.tobytes("png")))
#                         text = pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
#                         ocr_used += 1
#                     except Exception as e:
#                         logger.warning(f"OCR failed on page {i+1}: {e}")
#                 if text.strip():
#                     pages.append({"page": i + 1, "text": text})
#             if ocr_used:
#                 logger.info(f"OCR used on {ocr_used} page(s).")
#     except Exception as e:
#         logger.error(f"Could not open PDF: {e}")
#     return pages

# def _extract_image_text(path: str) -> str:
#     if not pytesseract:
#         return ""
#     try:
#         img = Image.open(path)
#         return pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
#     except UnidentifiedImageError:
#         return ""
#     except Exception:
#         return ""

# def extract_text_file_first(path: str) -> List[Dict]:
#     p = path.lower()
#     if p.endswith(".pdf"):
#         return _extract_pdf_text(path)
#     elif p.endswith((".png", ".jpg", ".jpeg")):
#         t = _extract_image_text(path)
#         return [{"page": 1, "text": t}] if t.strip() else []
#     else:
#         # .txt and other text-like files
#         try:
#             with open(path, "r", encoding="utf-8", errors="ignore") as f:
#                 return [{"page": 1, "text": f.read()}]
#         except Exception as e:
#             logger.error(f"Failed to read text file: {e}")
#             return []

# # ---------- Chunking ----------
# def _chunk_pages(pages: List[Dict]) -> List[Dict]:
#     chunks: List[Dict] = []
#     for entry in pages:
#         text = (entry.get("text") or "").strip()
#         if not text:
#             continue
#         i, n = 0, len(text)
#         while i < n:
#             j = min(i + CHUNK_SIZE, n)
#             chunks.append({"page": entry["page"], "text": text[i:j]})
#             i = max(j - CHUNK_OVERLAP, 0)
#     return chunks

# # ---------- Embeddings ----------
# def _embedder():
#     # batch + normalization keep memory/CPU calmer
#     emb = HuggingFaceEmbeddings(
#         model_name=EMBED_MODEL,
#         model_kwargs={"device": "cpu"},
#         encode_kwargs={"batch_size": EMBED_BATCH, "normalize_embeddings": True},
#     )
#     # warm-up (small)
#     _ = emb.embed_query("ping")
#     logger.info(f"Embeddings: {EMBED_MODEL} (batch={EMBED_BATCH})")
#     return emb

# # ---------- Main: per-user ingest ----------
# def process_file(file_path: str, user_id: str) -> Dict:
#     """
#     Ingest for a specific user:
#       - Move under uploads/{user_id}/
#       - Extract (PDF/text/image) with light OCR fallback
#       - Chunk with CHUNK_SIZE/CHUNK_OVERLAP
#       - Embed & save FAISS at vectorstore/{user_id}/docs/{doc_id}/
#       - Update per-user manifest; set first doc as active
#     """
#     paths = _user_dirs(user_id)

#     # Ensure file lives under uploads/{user_id}
#     src = Path(file_path).resolve()
#     if not str(src).startswith(str(paths["uploads"].resolve())):
#         dst = (paths["uploads"] / src.name).resolve()
#         if dst.exists():
#             ts = int(time.time() * 1000)
#             dst = paths["uploads"] / f"{dst.stem}_{ts}{dst.suffix}"
#         try:
#             src.replace(dst)
#         except Exception:
#             import shutil
#             shutil.copy2(file_path, dst)
#         src = dst

#     filename = src.name
#     doc_id = _doc_id_for(filename)
#     index_dir = paths["docs"] / doc_id
#     index_dir.mkdir(parents=True, exist_ok=True)

#     # Extract real text (NOT binary decode)
#     pages = extract_text_file_first(str(src))
#     if not pages:
#         raise ValueError("No extractable text found in file.")

#     # Chunk
#     chunks = _chunk_pages(pages)
#     if not chunks:
#         raise ValueError("No chunks generated from file.")

#     # Embed (gentle settings) and build FAISS
#     emb = _embedder()
#     texts = [c["text"] for c in chunks]
#     metas = [{"source": f"/uploads/{user_id}/{filename}", "doc_id": doc_id, "page": c["page"]} for c in chunks]

#     # Let LangChain handle batching via encode_kwargs above
#     db = FAISS.from_texts(texts, embedding=emb, metadatas=metas)
#     db.save_local(str(index_dir))

#     # Update manifest
#     manifest = _load_manifest(user_id)
#     manifest["docs"][doc_id] = {
#         "filename": filename,
#         "index_path": str(index_dir.as_posix()),
#         "uploaded_at": int(time.time()),
#     }
#     if not manifest.get("active_doc_id"):
#         manifest["active_doc_id"] = doc_id
#     _save_manifest(user_id, manifest)

#     logger.info(f"Ingested {filename} for user={user_id}: {len(chunks)} chunks → {index_dir}")
#     return {"doc_id": doc_id, "index_path": str(index_dir), "filename": filename}




import os, io, time, json, hashlib
from pathlib import Path
from typing import Dict, List, Iterator

#  Embeddings (cached) 
_EMB = None
def _get_embedder():
    """Load the HuggingFace embedder once (CPU) and reuse."""
    global _EMB
    if _EMB is None:
        from utils import load_embeddings  # respects EMBED_* envs
        _EMB = load_embeddings()
    return _EMB


OCR_LANGS            = os.getenv("OCR_LANGS", "eng")
MIN_TEXT_CHARS       = int(os.getenv("MIN_TEXT_CHARS", "50"))

# Bigger chunks = fewer vectors = faster ingestion
CHUNK_SIZE           = int(os.getenv("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP        = int(os.getenv("CHUNK_OVERLAP", "50"))  

# Hard caps to keep things lightweight
MAX_CHUNKS           = int(os.getenv("MAX_CHUNKS", "1500"))         
PER_PAGE_MAX_CHUNKS  = int(os.getenv("PER_PAGE_MAX_CHUNKS", "4"))    
OCR_MAX_PAGES        = int(os.getenv("OCR_MAX_PAGES", "0"))         

MAX_PDF_PAGES        = int(os.getenv("MAX_PDF_PAGES", "60"))
MAX_CHARS_PER_PAGE   = int(os.getenv("MAX_CHARS_PER_PAGE", "20000"))
MAX_TOTAL_CHARS      = int(os.getenv("MAX_TOTAL_CHARS", "250000"))
CHUNK_BATCH_DOCS     = int(os.getenv("CHUNK_BATCH_DOCS", "128"))

#  Resource caps (quiet + single-thread) 
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
try:
    import torch
    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))
    torch.set_num_interop_threads(int(os.getenv("TORCH_INTEROP_THREADS", "1")))
except Exception:
    pass

import fitz  
from PIL import Image, UnidentifiedImageError

# OCR 
try:
    import pytesseract
    TESSERACT_PATH = os.getenv("TESSERACT_PATH")
    if TESSERACT_PATH:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
except Exception:
    pytesseract = None

from langchain_community.vectorstores import FAISS
from utils import get_logger

logger = get_logger(__name__)

#  Per-user layout 
BASE_UPLOADS = Path("uploads")
BASE_VS      = Path("vectorstore")
BASE_DATA    = Path("data") / "users"

def _doc_id_for(filename: str) -> str:
    name = Path(filename).name
    root = Path(name).stem
    h = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{root}_{h}"

def _user_dirs(user_id: str) -> Dict[str, Path]:
    u = str(user_id)
    up = BASE_UPLOADS / u
    dv = BASE_VS / u / "docs"
    md = BASE_DATA / u
    up.mkdir(parents=True, exist_ok=True)
    dv.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)
    return {"uploads": up, "docs": dv, "meta": md}

def _manifest_path(user_id: str) -> Path:
    return _user_dirs(user_id)["meta"] / "manifest.json"

def _load_manifest(user_id: str) -> Dict:
    mp = _manifest_path(user_id)
    if mp.exists():
        try:
            return json.loads(mp.read_text())
        except Exception:
            pass
    return {"active_doc_id": None, "docs": {}}

def _save_manifest(user_id: str, manifest: Dict) -> None:
    _manifest_path(user_id).write_text(json.dumps(manifest))

#  Extraction (PDF) 
def _extract_pdf_pages(path: str) -> Iterator[Dict]:
    """Yield {page:int, text:str} with page/char caps to avoid RAM blowups."""
    try:
        with fitz.open(path) as doc:
            n_pages = len(doc)
            limit = min(n_pages, MAX_PDF_PAGES) if MAX_PDF_PAGES > 0 else n_pages
            total = 0
            ocr_used = 0

            for i in range(limit):
                page = doc[i]
                try:
                    text = page.get_text("text") or ""
                except Exception:
                    text = ""

                # Light OCR only if needed and within cap
                if len(text.strip()) < MIN_TEXT_CHARS and pytesseract and ocr_used < OCR_MAX_PAGES:
                    try:
                        mat = fitz.Matrix(2, 2)  # modest upsample
                        pix = page.get_pixmap(matrix=mat, alpha=False)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        text = pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
                        ocr_used += 1
                    except Exception as e:
                        logger.warning(f"OCR failed on page {i+1}: {e}")

                # sanitize + cap per page
                text = " ".join(text.split())
                if not text:
                    continue
                if MAX_CHARS_PER_PAGE > 0 and len(text) > MAX_CHARS_PER_PAGE:
                    text = text[:MAX_CHARS_PER_PAGE]

                # cap total chars per file
                if MAX_TOTAL_CHARS > 0 and total + len(text) > MAX_TOTAL_CHARS:
                    remain = MAX_TOTAL_CHARS - total
                    if remain <= 0:
                        break
                    text = text[:remain]

                total += len(text)
                yield {"page": i + 1, "text": text}

                if MAX_TOTAL_CHARS > 0 and total >= MAX_TOTAL_CHARS:
                    break

            if ocr_used:
                logger.info(f"OCR used on {ocr_used} page(s).")

    except Exception as e:
        logger.error(f"PDF open failed: {e}")

def _extract_image_text(path: str) -> str:
    if not pytesseract:
        return ""
    try:
        img = Image.open(path)
        return pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
    except UnidentifiedImageError:
        return ""
    except Exception:
        return ""

def _extract_pages_any(path: str) -> Iterator[Dict]:
    p = path.lower()
    if p.endswith(".pdf"):
        yield from _extract_pdf_pages(path)
    elif p.endswith((".png", ".jpg", ".jpeg")):
        t = _extract_image_text(path)
        t = " ".join((t or "").split())
        if t:
            yield {"page": 1, "text": t}
    else:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = " ".join((f.read() or "").split())
            if MAX_TOTAL_CHARS > 0 and len(txt) > MAX_TOTAL_CHARS:
                txt = txt[:MAX_TOTAL_CHARS]
            if txt:
                yield {"page": 1, "text": txt}
        except Exception as e:
            logger.error(f"Read text file failed: {e}")

#  Chunking 
def _iter_chunks(pages: Iterator[Dict]) -> Iterator[Dict]:
    """
    Yield chunk dicts with:
      - global cap (MAX_CHUNKS)
      - per-page cap (PER_PAGE_MAX_CHUNKS)
      - deduplication (by SHA1 of text)
      - correct overlap progression (set CHUNK_OVERLAP=0 for max speed)
    """
    emitted = 0
    seen_hashes = set()

    for entry in pages:
        text = entry.get("text") or ""
        i, n = 0, len(text)
        per_page = 0

        while i < n:
            if MAX_CHUNKS and emitted >= MAX_CHUNKS:
                return 

            if PER_PAGE_MAX_CHUNKS and per_page >= PER_PAGE_MAX_CHUNKS:
                break  

            j = min(i + CHUNK_SIZE, n)
            chunk = text[i:j].strip()

            if len(chunk) >= max(80, CHUNK_SIZE // 6):
                h = hashlib.sha1(chunk.encode("utf-8")).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    yield {"page": entry["page"], "text": chunk}
                    emitted += 1
                    per_page += 1

            next_i = j - CHUNK_OVERLAP
            if next_i <= i:
                next_i = j
            i = next_i


def process_file(file_path: str, user_id: str) -> Dict:
    """
    - Move file under uploads/{user_id}/
    - Extract → Chunk (streamed) with strict caps & dedupe
    - Build FAISS in small batches (no giant arrays)
    - Save index at vectorstore/{user_id}/docs/{doc_id}/
    - Update manifest (and set first doc as active)
    """
    logger.info(
        f"Ingest limits: PAGES≤{MAX_PDF_PAGES}, TOTAL_CHARS≤{MAX_TOTAL_CHARS}, "
        f"CHUNK_SIZE={CHUNK_SIZE}/{CHUNK_OVERLAP}, MAX_CHUNKS={MAX_CHUNKS}, "
        f"PER_PAGE_MAX_CHUNKS={PER_PAGE_MAX_CHUNKS}, OCR_MAX_PAGES={OCR_MAX_PAGES}"
    )

    paths = _user_dirs(user_id)

    # Ensure file resides under uploads/{user_id}
    src = Path(file_path).resolve()
    if not str(src).startswith(str(paths["uploads"].resolve())):
        dst = (paths["uploads"] / src.name).resolve()
        if dst.exists():
            ts = int(time.time() * 1000)
            dst = paths["uploads"] / f"{dst.stem}_{ts}{dst.suffix}"
        try:
            src.replace(dst)
        except Exception:
            import shutil
            shutil.copy2(file_path, dst)
        src = dst

    filename = src.name
    doc_id = _doc_id_for(filename)
    index_dir = (paths["docs"] / doc_id)
    index_dir.mkdir(parents=True, exist_ok=True)

    
    pages_iter = _extract_pages_any(str(src))
    chunks_iter = _iter_chunks(pages_iter)


    emb = _get_embedder()

    # Build FAISS in batches to avoid high RAM
    db = None
    batch_texts: List[str] = []
    batch_metas: List[Dict] = []
    total_chunks = 0

    def _flush_batch(current_db):
        nonlocal batch_texts, batch_metas
        if not batch_texts:
            return current_db
        if current_db is None:
            current_db = FAISS.from_texts(batch_texts, embedding=emb, metadatas=batch_metas)
        else:
            current_db.add_texts(batch_texts, metadatas=batch_metas)
        batch_texts, batch_metas = [], []
        return current_db

    # Heartbeat logging so terminal shows work
    log_every = max(1, CHUNK_BATCH_DOCS * 4) 
    last_log = 0

    for idx, ch in enumerate(chunks_iter, start=1):
        batch_texts.append(ch["text"])
        batch_metas.append({
            "source": f"/uploads/{user_id}/{filename}",
            "doc_id": doc_id,
            "page": ch["page"],
        })
        total_chunks += 1

        if len(batch_texts) >= CHUNK_BATCH_DOCS:
            db = _flush_batch(db)

        if idx - last_log >= log_every:
            logger.info(f"Ingesting {filename}: processed {idx} chunks so far...")
            last_log = idx

    db = _flush_batch(db)

    if db is None:
        raise ValueError("No text extracted; nothing to index.")

    db.save_local(str(index_dir))


    manifest = _load_manifest(user_id)
    manifest["docs"][doc_id] = {
        "filename": filename,
        "index_path": str(index_dir.as_posix()),
        "uploaded_at": int(time.time()),
        "chunks": total_chunks,
    }
    if not manifest.get("active_doc_id"):
        manifest["active_doc_id"] = doc_id
    _save_manifest(user_id, manifest)

    logger.info(f"Ingest done: {filename} → {total_chunks} chunks, saved to {index_dir}")
    return {"doc_id": doc_id, "index_path": str(index_dir), "filename": filename}
