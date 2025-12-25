# # # # # ----------------------------
# # # # # app.py  (UniSync RAG / UI+API)
# # # # # ----------------------------

# # # # # Reduce TensorFlow/log noise in console (safe; optional)
# # # # import os
# # # # os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TF INFO logs
# # # # os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # deterministic + quieter

# # # # import time
# # # # import uuid
# # # # import glob
# # # # import json
# # # # from pathlib import Path
# # # # from collections import defaultdict, deque
# # # # from typing import Deque, Dict

# # # # from flask import Flask, jsonify, request, send_from_directory, render_template, make_response
# # # # from werkzeug.utils import secure_filename
# # # # from dotenv import load_dotenv

# # # # # Local modules
# # # # from rag import rag_pipeline
# # # # from ingestion import process_file
# # # # from utils import get_logger, get_user_quota_status, user_global_ok_and_bump

# # # # load_dotenv()

# # # # # --- App setup
# # # # BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# # # # UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
# # # # TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
# # # # os.makedirs(UPLOAD_DIR, exist_ok=True)

# # # # APP_PORT = int(os.getenv("PORT", "5000"))
# # # # DEBUG = os.getenv("DEBUG", "true").lower() == "true"

# # # # app = Flask(__name__, template_folder=TEMPLATES_DIR)
# # # # logger = get_logger(__name__)

# # # # # Modes & naming
# # # # AI_NAME = os.getenv("AI_NAME", "Janus-AI")
# # # # DEFAULT_MODE = (os.getenv("DEFAULT_MODE") or "study").lower()
# # # # MODE_ALIASES = {
# # # #     "study": "study", "basic": "study", "auto": "study",
# # # #     "research": "research", "advanced": "research", "adv": "research", "deep": "research",
# # # # }
# # # # def normalize_mode(value: str) -> str:
# # # #     return MODE_ALIASES.get((value or DEFAULT_MODE).lower(), "study")

# # # # # Memory
# # # # HISTORY: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=12))

# # # # # Helpers
# # # # ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
# # # # def _allowed(filename: str) -> bool:
# # # #     return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS

# # # # def _json_response_with_cookie(resp, payload: dict, status: int = 200):
# # # #     """Attach JSON to an existing response (that may already have Set-Cookie)."""
# # # #     resp.set_data(json.dumps(payload))
# # # #     resp.headers["Content-Type"] = "application/json"
# # # #     resp.status_code = status
# # # #     return resp

# # # # def _unique_filename(filename: str) -> str:
# # # #     base = secure_filename(os.path.splitext(filename)[0]) or "file"
# # # #     ext = os.path.splitext(filename)[1].lower()
# # # #     stamp = int(time.time() * 1000)
# # # #     return f"{base}_{stamp}{ext}"

# # # # def get_or_set_user_id(resp=None):
# # # #     """
# # # #     Prefer header X-User-Id; else cookie user_id. If missing, create one.
# # # #     In dev (HTTP) secure=False so the cookie sticks; in HTTPS secure=True.
# # # #     You can override via COOKIE_SECURE=true/false env.
# # # #     """
# # # #     uid = request.headers.get("X-User-Id") or request.cookies.get("user_id")
# # # #     if uid:
# # # #         return uid, resp

# # # #     uid = str(uuid.uuid4())
# # # #     if resp is None:
# # # #         resp = make_response()

# # # #     # Decide cookie security
# # # #     env_override = os.getenv("COOKIE_SECURE")
# # # #     if env_override is not None:
# # # #         secure_flag = env_override.lower() == "true"
# # # #     else:
# # # #         # secure only when actually HTTPS
# # # #         secure_flag = bool(request.is_secure)

# # # #     resp.set_cookie(
# # # #         "user_id", uid,
# # # #         httponly=False, samesite="Lax", secure=secure_flag
# # # #     )
# # # #     return uid, resp

# # # # # ---------- Vectorstore mgmt (per-user)
# # # # @app.get("/api/vectorstores")
# # # # def list_user_indices():
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)
# # # #     mfile = Path("data") / "users" / user_id / "manifest.json"
# # # #     out = {"ok": True, "active_doc_id": None, "docs": []}
# # # #     if mfile.exists():
# # # #         try:
# # # #             m = json.loads(mfile.read_text())
# # # #             out["active_doc_id"] = m.get("active_doc_id")
# # # #             for doc_id, info in (m.get("docs") or {}).items():
# # # #                 out["docs"].append({"doc_id": doc_id, **info})
# # # #         except Exception as e:
# # # #             return _json_response_with_cookie(resp, {"ok": False, "error": str(e)}, 500)
# # # #     return _json_response_with_cookie(resp, out, 200)

# # # # @app.post("/api/active_index")
# # # # def set_active_index():
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)
# # # #     body = request.get_json(force=True) or {}
# # # #     doc_id = body.get("doc_id")
# # # #     if not doc_id:
# # # #         return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id required"}, 400)
# # # #     mfile = Path("data") / "users" / user_id / "manifest.json"
# # # #     if not mfile.exists():
# # # #         return _json_response_with_cookie(resp, {"ok": False, "error": "No documents for this user"}, 404)
# # # #     m = json.loads(mfile.read_text())
# # # #     if doc_id not in (m.get("docs") or {}):
# # # #         return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id not found"}, 404)
# # # #     m["active_doc_id"] = doc_id
# # # #     mfile.write_text(json.dumps(m))
# # # #     return _json_response_with_cookie(resp, {"ok": True, "active_doc_id": doc_id}, 200)

# # # # # ---------- Static / uploads
# # # # @app.route("/", methods=["GET"])
# # # # def root():
# # # #     return render_template("index.html")

# # # # @app.route("/uploads/<path:filename>", methods=["GET"])
# # # # def serve_upload(filename):
# # # #     return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)

# # # # @app.get("/api/uploads")
# # # # def api_uploads():
# # # #     """
# # # #     List uploaded files for THIS user only (per-user folder).
# # # #     """
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)
# # # #     user_dir = os.path.join(UPLOAD_DIR, user_id)
# # # #     files = []
# # # #     try:
# # # #         if os.path.isdir(user_dir):
# # # #             for name in os.listdir(user_dir):
# # # #                 path = os.path.join(user_dir, name)
# # # #                 if os.path.isfile(path):
# # # #                     files.append({
# # # #                         "filename": name,
# # # #                         "url": f"/uploads/{user_id}/{name}",
# # # #                         "size": os.path.getsize(path)
# # # #                     })
# # # #     except Exception as e:
# # # #         logger.error(f"List uploads error: {e}")
# # # #         return _json_response_with_cookie(resp, {"files": [], "error": str(e)}, 200)
# # # #     files.sort(key=lambda x: x["filename"], reverse=True)
# # # #     return _json_response_with_cookie(resp, {"files": files}, 200)

# # # # # ---------- Identity / quota
# # # # @app.get("/api/me")
# # # # def whoami():
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)
# # # #     return _json_response_with_cookie(resp, {"user_id": user_id}, 200)

# # # # @app.get("/api/quota")
# # # # def api_quota():
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)
# # # #     payload = get_user_quota_status(user_id)
# # # #     return _json_response_with_cookie(resp, payload, 200)

# # # # # ---------- Upload + ingest
# # # # @app.post("/api/upload")
# # # # def api_upload():
# # # #     """Accept PDFs/images/txt, save to /uploads/{user_id}, ingest, return URL + doc metadata."""
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)

# # # #     if "file" not in request.files:
# # # #         return _json_response_with_cookie(resp, {"status": "error", "error": "No file part"}, 400)
# # # #     file = request.files["file"]
# # # #     if not file or not file.filename:
# # # #         return _json_response_with_cookie(resp, {"status": "error", "error": "No file selected"}, 400)
# # # #     if not _allowed(file.filename):
# # # #         return _json_response_with_cookie(resp, {"status": "error", "error": "Unsupported file type"}, 400)

# # # #     try:
# # # #         filename = _unique_filename(file.filename)
# # # #         user_dir = os.path.join(UPLOAD_DIR, user_id)   # per-user folder
# # # #         os.makedirs(user_dir, exist_ok=True)
# # # #         save_path = os.path.join(user_dir, filename)
# # # #         file.save(save_path)
# # # #         logger.info(f"File uploaded: {filename} by user={user_id}")

# # # #         # Ingest per-user (synchronous, but lightweight after your ingestion patches)
# # # #         try:
# # # #             result = process_file(save_path, user_id=user_id)
# # # #             status = "ingested"
# # # #         except Exception as ing_e:
# # # #             logger.error(f"Ingestion error for {filename}: {ing_e}", exc_info=True)
# # # #             status = "saved_only"
# # # #             result = {}

# # # #         payload = {
# # # #             "status": status,
# # # #             "filename": filename,
# # # #             "url": f"/uploads/{user_id}/{filename}",
# # # #             "doc": result
# # # #         }
# # # #         return _json_response_with_cookie(resp, payload, 200)

# # # #     except Exception as e:
# # # #         logger.error(f"Upload error: {e}", exc_info=True)
# # # #         return _json_response_with_cookie(resp, {"status": "error", "error": str(e)}, 500)

# # # # # ---------- Ask
# # # # # @app.post("/ask")
# # # # # def ask():
# # # # #     """
# # # # #     Q&A with conversation memory, per-user quota, and scope control.
# # # # #     Body: { query?: str, question?: str, mode?: str, scope?: "active"|"all", chat_id?: str, history?: [...], images?: [...] }
# # # # #     """
# # # # #     resp = make_response()
# # # # #     user_id, resp = get_or_set_user_id(resp)

# # # # #     try:
# # # # #         data = request.get_json(force=True) or {}
# # # # #         raw_query = (data.get("query") or data.get("question") or "").strip()
# # # # #         chat_id = data.get("chat_id") or "default"
# # # # #         client_history = data.get("history") or []
# # # # #         images = data.get("images") or []
# # # # #         mode = normalize_mode(data.get("mode") or "study")
# # # # #         scope = (data.get("scope") or "active").lower()  # "active" or "all"

# # # # #         logger.info(f"User query: {raw_query or '[no-text]'} (mode={mode}, scope={scope}, user={user_id})")

# # # # #         if not raw_query and not images:
# # # # #             return _json_response_with_cookie(resp, {
# # # # #                 "ok": False, "error": "NO_INPUT", "message": "No query or images provided."
# # # # #             }, 400)

# # # # #         # Merge short client history
# # # # #         for m in client_history[-20:]:
# # # # #             if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
# # # # #                 content = (m.get("content") or "").strip()
# # # # #                 if content:
# # # # #                     HISTORY[chat_id].append({"role": m["role"], "content": content})

# # # # #         # Push current user turn
# # # # #         HISTORY[chat_id].append({"role": "user", "content": raw_query or "[Image(s) only]"})

# # # # #         # Enforce per-user global quota (10/day by default)
# # # # #         if not user_global_ok_and_bump(user_id):
# # # # #             status = get_user_quota_status(user_id)
# # # # #             return _json_response_with_cookie(resp, {
# # # # #                 "ok": False,
# # # # #                 "error": "USER_QUOTA_EXCEEDED",
# # # # #                 "message": "You’ve reached today’s limit for your account.",
# # # # #                 "quota": status
# # # # #             }, 429)

# # # # #         # Call pipeline (PASS scope + user_id)
# # # # #         out = rag_pipeline(
# # # # #             query=raw_query,
# # # # #             mode=mode,
# # # # #             history=list(HISTORY[chat_id]),
# # # # #             images=images,
# # # # #             user_id=user_id,
# # # # #             scope=scope
# # # # #         )

# # # # #         # Save assistant turn
# # # # #         answer_text = (out.get("answer") or "").strip() if isinstance(out, dict) else str(out)
# # # # #         if answer_text:
# # # # #             HISTORY[chat_id].append({"role": "assistant", "content": answer_text})

# # # # #         return _json_response_with_cookie(resp, {"ok": True, **out}, 200)

# # # # #     except Exception as e:
# # # # #         logger.error(f"Ask endpoint error: {e}", exc_info=True)
# # # # #         return _json_response_with_cookie(resp, {
# # # # #             "ok": False,
# # # # #             "title": "Temporarily unavailable",
# # # # #             "answer": f"Generation failed: {str(e)}",
# # # # #             "key_points": [],
# # # # #             "study_tip": "Try again later or simplify your question.",
# # # # #             "follow_up": []
# # # # #         }, 500)


# # # # from rag import rag_pipeline
# # # # from utils import call_llm  # simple wrapper around your LLM

# # # # def _wants_notes_only(q: str) -> bool:
# # # #     if not q:
# # # #         return False
# # # #     ql = q.lower()
# # # #     triggers = [
# # # #         "from my notes", "based on my notes", "according to my notes",
# # # #         "from my course material", "based on my course material",
# # # #         "use my notes", "use my document", "use my pdf"
# # # #     ]
# # # #     return any(t in ql for t in triggers)

# # # # @app.post("/ask")
# # # # def ask():
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)

# # # #     try:
# # # #         data = request.get_json(force=True) or {}
# # # #         raw_query = (data.get("query") or data.get("question") or "").strip()
# # # #         chat_id = data.get("chat_id") or "default"
# # # #         client_history = data.get("history") or []
# # # #         images = data.get("images") or []
# # # #         mode = normalize_mode(data.get("mode") or "study")

# # # #         # ⬇️ DEFAULT: no RAG unless requested
# # # #         scope = (data.get("scope") or "none").lower()  # "none" | "active" | "all"

# # # #         logger.info(f"User query: {raw_query or '[no-text]'} (mode={mode}, scope={scope}, user={user_id})")

# # # #         if not raw_query and not images:
# # # #             return _json_response_with_cookie(resp, {
# # # #                 "ok": False, "error": "NO_INPUT", "message": "No query or images provided."
# # # #             }, 400)

# # # #         # Merge short client history
# # # #         for m in client_history[-20:]:
# # # #             if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
# # # #                 content = (m.get("content") or "").strip()
# # # #                 if content:
# # # #                     HISTORY[chat_id].append({"role": m["role"], "content": content})

# # # #         # Current user turn
# # # #         HISTORY[chat_id].append({"role": "user", "content": raw_query or "[Image(s) only]"})

# # # #         # Quota
# # # #         if not user_global_ok_and_bump(user_id):
# # # #             status = get_user_quota_status(user_id)
# # # #             return _json_response_with_cookie(resp, {
# # # #                 "ok": False,
# # # #                 "error": "USER_QUOTA_EXCEEDED",
# # # #                 "message": "You’ve reached today’s limit for your account.",
# # # #                 "quota": status
# # # #             }, 429)

# # # #         # 🚦 Decide answering mode
# # # #         notes_triggered = _wants_notes_only(raw_query)
# # # #         use_rag = notes_triggered or scope in ("active", "all")

# # # #         if use_rag:
# # # #             logger.info(f"RAG mode engaged (triggered={notes_triggered}, scope={scope})")
# # # #             out = rag_pipeline(
# # # #                 query=raw_query,
# # # #                 mode=mode,
# # # #                 history=list(HISTORY[chat_id]),
# # # #                 images=images,
# # # #                 user_id=user_id,
# # # #                 scope=("active" if notes_triggered and scope == "none" else scope)
# # # #             )
# # # #         else:
# # # #             logger.info("Free LLM mode (no RAG)")
# # # #             answer = call_llm(
# # # #                 prompt=raw_query,
# # # #                 history=list(HISTORY[chat_id]),
# # # #                 mode=mode
# # # #             )
# # # #             out = {"answer": answer, "key_points": [], "follow_up": [], "chunks_used": 0}

# # # #         # Save assistant turn
# # # #         answer_text = (out.get("answer") or "").strip() if isinstance(out, dict) else str(out)
# # # #         if answer_text:
# # # #             HISTORY[chat_id].append({"role": "assistant", "content": answer_text})

# # # #         return _json_response_with_cookie(resp, {"ok": True, **out}, 200)

# # # #     except Exception as e:
# # # #         logger.error(f"Ask endpoint error: {e}", exc_info=True)
# # # #         return _json_response_with_cookie(resp, {
# # # #             "ok": False,
# # # #             "title": "Temporarily unavailable",
# # # #             "answer": f"Generation failed: {str(e)}",
# # # #             "key_points": [],
# # # #             "study_tip": "Try again later or simplify your question.",
# # # #             "follow_up": []
# # # #         }, 500)


# # # # # ---------- Optional debug endpoint (ACTIVE index for this user)
# # # # from langchain_community.vectorstores import FAISS
# # # # from utils import load_embeddings  # use same cached config for embeddings

# # # # @app.get("/api/debug/vectorstore")
# # # # def debug_vectorstore():
# # # #     """
# # # #     Shows the ACTIVE doc index for THIS user.
# # # #     """
# # # #     resp = make_response()
# # # #     user_id, resp = get_or_set_user_id(resp)
# # # #     mfile = Path("data") / "users" / user_id / "manifest.json"
# # # #     info = {"user_id": user_id, "active_index_path": None, "faiss_ntotal": None}
# # # #     try:
# # # #         if mfile.exists():
# # # #             m = json.loads(mfile.read_text())
# # # #             active = m.get("active_doc_id")
# # # #             if active and active in (m.get("docs") or {}):
# # # #                 path = m["docs"][active]["index_path"]
# # # #                 info["active_index_path"] = path
# # # #                 emb = load_embeddings()  # same model/batch as ingestion
# # # #                 db = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
# # # #                 ntotal = getattr(getattr(db, "index", None), "ntotal", None)
# # # #                 info["faiss_ntotal"] = int(ntotal) if ntotal is not None else None
# # # #     except Exception as e:
# # # #         info["load_error"] = str(e)
# # # #     return _json_response_with_cookie(resp, info, 200)

# # # # # ---------- Startup
# # # # if __name__ == "__main__":
# # # #     logger.info(f"Starting UniSync RAG (UI + API) on port {APP_PORT}, debug={DEBUG}")
# # # #     app.run(
# # # #         host="0.0.0.0",
# # # #         port=APP_PORT,
# # # #         debug=DEBUG,
# # # #         use_reloader=False,
# # # #         threaded=False
# # # #     )





# # # import os
# # # os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TF INFO logs
# # # os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# # # import time
# # # import uuid
# # # import json
# # # from pathlib import Path
# # # from collections import defaultdict, deque
# # # from typing import Deque, Dict, List
# # # from google import genai
# # # from google.genai.types import HttpOptions

# # # from flask import Flask, jsonify, request, send_from_directory, render_template, make_response
# # # from werkzeug.utils import secure_filename
# # # from dotenv import load_dotenv

# # # load_dotenv()

# # # # App setup
# # # BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# # # UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
# # # TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
# # # os.makedirs(UPLOAD_DIR, exist_ok=True)

# # # APP_PORT = int(os.getenv("PORT", "5000"))
# # # DEBUG = os.getenv("DEBUG", "true").lower() == "true"

# # # app = Flask(__name__, template_folder=TEMPLATES_DIR)

# # # from rag import rag_pipeline
# # # from ingestion import process_file
# # # from utils import (
# # #     get_logger,
# # #     get_user_quota_status,
# # #     user_global_ok_and_bump,
# # #     load_embeddings,  
# # #     call_gemini_with_rotation,
# # # )

# # # logger = get_logger(__name__)

# # # # Modes & naming
# # # AI_NAME = os.getenv("AI_NAME", "Janus-AI")
# # # DEFAULT_MODE = (os.getenv("DEFAULT_MODE") or "study").lower()
# # # MODE_ALIASES = {
# # #     "study": "study", "basic": "study", "auto": "study",
# # #     "research": "research", "advanced": "research", "adv": "research", "deep": "research",
# # # }
# # # def normalize_mode(value: str) -> str:
# # #     return MODE_ALIASES.get((value or DEFAULT_MODE).lower(), "study")

# # # # Memory
# # # HISTORY: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=12))

# # # # Helpers
# # # ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
# # # def _allowed(filename: str) -> bool:
# # #     return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS

# # # def _json_response_with_cookie(resp, payload: dict, status: int = 200):
# # #     """Attach JSON to an existing response (that may already have Set-Cookie)."""
# # #     resp.set_data(json.dumps(payload))
# # #     resp.headers["Content-Type"] = "application/json"
# # #     resp.status_code = status
# # #     return resp

# # # def _unique_filename(filename: str) -> str:
# # #     base = secure_filename(os.path.splitext(filename)[0]) or "file"
# # #     ext = os.path.splitext(filename)[1].lower()
# # #     stamp = int(time.time() * 1000)
# # #     return f"{base}_{stamp}{ext}"

# # # def get_or_set_user_id(resp=None):
# # #     """
# # #     Prefer header X-User-Id; else cookie user_id. If missing, create one.
# # #     In dev (HTTP) secure=False so the cookie sticks; in HTTPS secure=True.
# # #     You can override via COOKIE_SECURE=true/false env.
# # #     """
# # #     uid = request.headers.get("X-User-Id") or request.cookies.get("user_id")
# # #     if uid:
# # #         return uid, resp

# # #     uid = str(uuid.uuid4())
# # #     if resp is None:
# # #         resp = make_response()

# # #     # cookie security 
# # #     env_override = os.getenv("COOKIE_SECURE")
# # #     if env_override is not None:
# # #         secure_flag = env_override.lower() == "true"
# # #     else:
# # #         # secure only when actually HTTPS
# # #         secure_flag = bool(request.is_secure)

# # #     resp.set_cookie(
# # #         "user_id", uid,
# # #         httponly=False, samesite="Lax", secure=secure_flag
# # #     )
# # #     return uid, resp

# # # # Vectorstore management (per-user)
# # # @app.get("/api/vectorstores")
# # # def list_user_indices():
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)
# # #     mfile = Path("data") / "users" / user_id / "manifest.json"
# # #     out = {"ok": True, "active_doc_id": None, "docs": []}
# # #     if mfile.exists():
# # #         try:
# # #             m = json.loads(mfile.read_text())
# # #             out["active_doc_id"] = m.get("active_doc_id")
# # #             for doc_id, info in (m.get("docs") or {}).items():
# # #                 out["docs"].append({"doc_id": doc_id, **info})
# # #         except Exception as e:
# # #             return _json_response_with_cookie(resp, {"ok": False, "error": str(e)}, 500)
# # #     return _json_response_with_cookie(resp, out, 200)

# # # @app.post("/api/active_index")
# # # def set_active_index():
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)
# # #     body = request.get_json(force=True) or {}
# # #     doc_id = body.get("doc_id")
# # #     if not doc_id:
# # #         return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id required"}, 400)
# # #     mfile = Path("data") / "users" / user_id / "manifest.json"
# # #     if not mfile.exists():
# # #         return _json_response_with_cookie(resp, {"ok": False, "error": "No documents for this user"}, 404)
# # #     m = json.loads(mfile.read_text())
# # #     if doc_id not in (m.get("docs") or {}):
# # #         return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id not found"}, 404)
# # #     m["active_doc_id"] = doc_id
# # #     mfile.write_text(json.dumps(m))
# # #     return _json_response_with_cookie(resp, {"ok": True, "active_doc_id": doc_id}, 200)

# # # #uploads
# # # @app.route("/", methods=["GET"])
# # # def root():
# # #     return render_template("index.html")

# # # @app.route("/uploads/<path:filename>", methods=["GET"])
# # # def serve_upload(filename):
# # #     return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)

# # # @app.get("/api/uploads")
# # # def api_uploads():
# # #     """
# # #     List uploaded files for THIS user only (per-user folder).
# # #     """
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)
# # #     user_dir = os.path.join(UPLOAD_DIR, user_id)
# # #     files = []
# # #     try:
# # #         if os.path.isdir(user_dir):
# # #             for name in os.listdir(user_dir):
# # #                 path = os.path.join(user_dir, name)
# # #                 if os.path.isfile(path):
# # #                     files.append({
# # #                         "filename": name,
# # #                         "url": f"/uploads/{user_id}/{name}",
# # #                         "size": os.path.getsize(path)
# # #                     })
# # #     except Exception as e:
# # #         logger.error(f"List uploads error: {e}")
# # #         return _json_response_with_cookie(resp, {"files": [], "error": str(e)}, 200)
# # #     files.sort(key=lambda x: x["filename"], reverse=True)
# # #     return _json_response_with_cookie(resp, {"files": files}, 200)

# # # #quota
# # # @app.get("/api/me")
# # # def whoami():
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)
# # #     return _json_response_with_cookie(resp, {"user_id": user_id}, 200)

# # # @app.get("/api/quota")
# # # def api_quota():
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)
# # #     payload = get_user_quota_status(user_id)
# # #     return _json_response_with_cookie(resp, payload, 200)

# # # # Upload + ingest
# # # @app.post("/api/upload")
# # # def api_upload():
# # #     """Accept PDFs/images/txt, save to /uploads/{user_id}, ingest, return URL + doc metadata."""
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)

# # #     if "file" not in request.files:
# # #         return _json_response_with_cookie(resp, {"status": "error", "error": "No file part"}, 400)
# # #     file = request.files["file"]
# # #     if not file or not file.filename:
# # #         return _json_response_with_cookie(resp, {"status": "error", "error": "No file selected"}, 400)
# # #     if not _allowed(file.filename):
# # #         return _json_response_with_cookie(resp, {"status": "error", "error": "Unsupported file type"}, 400)

# # #     try:
# # #         filename = _unique_filename(file.filename)
# # #         user_dir = os.path.join(UPLOAD_DIR, user_id)   # per-user folder
# # #         os.makedirs(user_dir, exist_ok=True)
# # #         save_path = os.path.join(user_dir, filename)
# # #         file.save(save_path)
# # #         logger.info(f"File uploaded: {filename} by user={user_id}")

# # #         # Ingest per-user (synchronous, but lightweight)
# # #         try:
# # #             result = process_file(save_path, user_id=user_id)
# # #             status = "ingested"
# # #         except Exception as ing_e:
# # #             logger.error(f"Ingestion error for {filename}: {ing_e}", exc_info=True)
# # #             status = "saved_only"
# # #             result = {}

# # #         payload = {
# # #             "status": status,
# # #             "filename": filename,
# # #             "url": f"/uploads/{user_id}/{filename}",
# # #             "doc": result
# # #         }
# # #         return _json_response_with_cookie(resp, payload, 200)

# # #     except Exception as e:
# # #         logger.error(f"Upload error: {e}", exc_info=True)
# # #         return _json_response_with_cookie(resp, {"status": "error", "error": str(e)}, 500)



# # # client = genai.Client(
# # #     api_key=os.environ["GEMINI_API_KEY"],
# # #     http_options=HttpOptions(api_version="v1")
# # # )

# # # def get_model_pair():
# # #     primary = os.getenv("GENAI_MODEL_PRIMARY") or os.getenv("GENAI_MODEL") or "gemini-2.5-flash"
# # #     backup  = os.getenv("GENAI_MODEL_BACKUP")  or "gemini-2.0-flash"
# # #     return primary, backup


# # # def _wants_notes_only(q: str) -> bool:
# # #     if not q:
# # #         return False
# # #     ql = q.lower()
# # #     triggers = [
# # #         "from my notes", "based on my notes", "according to my notes",
# # #         "from my course material", "based on my course material",
# # #         "use my notes", "use my document", "use my pdf"
# # #     ]
# # #     return any(t in ql for t in triggers)

# # # def _compose_prompt_with_history(prompt: str, history: List[Dict[str, str]]) -> str:
# # #     """Flatten tiny chat history for simple Gemini prompt."""
# # #     msgs = []
# # #     for m in history[-10:]:
# # #         role = m.get("role", "user")
# # #         content = (m.get("content") or "").strip()
# # #         if content:
# # #             msgs.append(f"{role}: {content}")
# # #     msgs.append(f"user: {prompt}")
# # #     return "\n".join(msgs)

# # # @app.post("/ask")
# # # def ask():
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)

# # #     try:
# # #         data = request.get_json(force=True) or {}
# # #         raw_query = (data.get("query") or data.get("question") or "").strip()
# # #         chat_id = data.get("chat_id") or "default"
# # #         client_history = data.get("history") or []
# # #         images = data.get("images") or []
# # #         mode = normalize_mode(data.get("mode") or "study")

# # #         #DEFAULT: no RAG unless requested
# # #         scope = (data.get("scope") or "none").lower() 

# # #         logger.info(f"User query: {raw_query or '[no-text]'} (mode={mode}, scope={scope}, user={user_id})")

# # #         if not raw_query and not images:
# # #             return _json_response_with_cookie(resp, {
# # #                 "ok": False, "error": "NO_INPUT", "message": "No query or images provided."
# # #             }, 400)

# # #         #Merge short client history
# # #         for m in client_history[-20:]:
# # #             if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
# # #                 content = (m.get("content") or "").strip()
# # #                 if content:
# # #                     HISTORY[chat_id].append({"role": m["role"], "content": content})

# # #         # Current user turn
# # #         HISTORY[chat_id].append({"role": "user", "content": raw_query or "[Image(s) only]"})

# # #         # Quota (global)
# # #         if not user_global_ok_and_bump(user_id):
# # #             status = get_user_quota_status(user_id)
# # #             return _json_response_with_cookie(resp, {
# # #                 "ok": False,
# # #                 "error": "USER_QUOTA_EXCEEDED",
# # #                 "message": "You’ve reached today’s limit for your account.",
# # #                 "quota": status
# # #             }, 429)

# # #         #Decide answering mode
# # #         notes_triggered = _wants_notes_only(raw_query)
# # #         use_rag = notes_triggered or scope in ("active", "all")

# # #         if use_rag:
# # #             logger.info(f"RAG mode engaged (triggered={notes_triggered}, scope={scope})")
# # #             out = rag_pipeline(
# # #                 query=raw_query,
# # #                 mode=mode,
# # #                 history=list(HISTORY[chat_id]),
# # #                 images=images,
# # #                 user_id=user_id,
# # #                 scope=("active" if notes_triggered and scope == "none" else scope)
# # #             )
# # #         else:
# # #             logger.info("Free LLM mode (no RAG)")
# # #             client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
# # #             prompt = _compose_prompt_with_history(raw_query, list(HISTORY[chat_id]))
# # #             text, used_model = call_gemini_with_rotation(client, prompt, user_id=user_id)
# # #             out = {
# # #                 "answer": text,
# # #                 "key_points": [],
# # #                 "follow_up": [],
# # #                 "chunks_used": 0,
# # #                 "model_used": used_model
# # #             }
# # #         answer_text = (out.get("answer") or "").strip() if isinstance(out, dict) else str(out)
# # #         if answer_text:
# # #             HISTORY[chat_id].append({"role": "assistant", "content": answer_text})

# # #         return _json_response_with_cookie(resp, {"ok": True, **out}, 200)

# # #     except Exception as e:
# # #         logger.error(f"Ask endpoint error: {e}", exc_info=True)
# # #         return _json_response_with_cookie(resp, {
# # #             "ok": False,
# # #             "title": "Temporarily unavailable",
# # #             "answer": f"Generation failed: {str(e)}",
# # #             "key_points": [],
# # #             "study_tip": "Try again later or simplify your question.",
# # #             "follow_up": []
# # #         }, 500)

# # # from langchain_community.vectorstores import FAISS

# # # @app.get("/api/debug/vectorstore")
# # # def debug_vectorstore():
# # #     """
# # #     Shows the ACTIVE doc index for THIS user.
# # #     """
# # #     resp = make_response()
# # #     user_id, resp = get_or_set_user_id(resp)
# # #     mfile = Path("data") / "users" / user_id / "manifest.json"
# # #     info = {"user_id": user_id, "active_index_path": None, "faiss_ntotal": None}
# # #     try:
# # #         if mfile.exists():
# # #             m = json.loads(mfile.read_text())
# # #             active = m.get("active_doc_id")
# # #             if active and active in (m.get("docs") or {}):
# # #                 path = m["docs"][active]["index_path"]
# # #                 info["active_index_path"] = path
# # #                 emb = load_embeddings() 
# # #                 db = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
# # #                 ntotal = getattr(getattr(db, "index", None), "ntotal", None)
# # #                 info["faiss_ntotal"] = int(ntotal) if ntotal is not None else None
# # #     except Exception as e:
# # #         info["load_error"] = str(e)
# # #     return _json_response_with_cookie(resp, info, 200)

# # # # activate
# # # if __name__ == "__main__":
# # #     logger.info(f"Starting UniSync RAG (UI + API) on port {APP_PORT}, debug={DEBUG}")
# # #     app.run(
# # #         host="0.0.0.0",
# # #         port=APP_PORT,
# # #         debug=DEBUG,
# # #         use_reloader=False,
# # #         threaded=False
# # #     )

# import os
# os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TF INFO logs
# os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# import time
# import uuid
# import json
# from pathlib import Path
# from collections import defaultdict, deque
# from typing import Deque, Dict, List

# from google import genai
# from google.genai.types import HttpOptions

# from flask import Flask, request, send_from_directory, render_template, make_response
# from werkzeug.utils import secure_filename
# from dotenv import load_dotenv

# from rag import rag_pipeline
# from ingestion import process_file
# from utils import (
#     get_logger,
#     get_user_quota_status,
#     user_global_ok_and_bump,
#     load_embeddings,
#     call_gemini_with_rotation,
# )

# 
# # App & config
# # -------------------------------------------------------------------

# load_dotenv()

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
# TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
# os.makedirs(UPLOAD_DIR, exist_ok=True)

# APP_PORT = int(os.getenv("PORT", "5000"))
# DEBUG = os.getenv("DEBUG", "true").lower() == "true"

# app = Flask(__name__, template_folder=TEMPLATES_DIR)
# logger = get_logger(__name__)

# # Modes & naming
# AI_NAME = os.getenv("AI_NAME", "Janus-AI")
# DEFAULT_MODE = (os.getenv("DEFAULT_MODE") or "study").lower()
# MODE_ALIASES = {
#     "study": "study",
#     "basic": "study",
#     "auto": "study",
#     "research": "research",
#     "advanced": "research",
#     "adv": "research",
#     "deep": "research",
# }


# def normalize_mode(value: str) -> str:
#     return MODE_ALIASES.get((value or DEFAULT_MODE).lower(), "study")


# # Simple in-memory chat history per chat_id
# HISTORY: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=12))

# # -------------------------------------------------------------------
# # Helpers
# # -------------------------------------------------------------------

# ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}


# def _allowed(filename: str) -> bool:
#     return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS


# def _json_response_with_cookie(resp, payload: dict, status: int = 200):
#     """Attach JSON to an existing response (that may already have Set-Cookie)."""
#     resp.set_data(json.dumps(payload))
#     resp.headers["Content-Type"] = "application/json"
#     resp.status_code = status
#     return resp


# def _unique_filename(filename: str) -> str:
#     base = secure_filename(os.path.splitext(filename)[0]) or "file"
#     ext = os.path.splitext(filename)[1].lower()
#     stamp = int(time.time() * 1000)
#     return f"{base}_{stamp}{ext}"


# def get_or_set_user_id(resp=None):
#     """
#     Prefer header X-User-Id; else cookie user_id. If missing, create one.
#     In dev (HTTP) secure=False so the cookie sticks; in HTTPS secure=True.
#     You can override via COOKIE_SECURE=true/false env.
#     """
#     uid = request.headers.get("X-User-Id") or request.cookies.get("user_id")
#     if uid:
#         return uid, resp

#     uid = str(uuid.uuid4())
#     if resp is None:
#         resp = make_response()

#     env_override = os.getenv("COOKIE_SECURE")
#     if env_override is not None:
#         secure_flag = env_override.lower() == "true"
#     else:
#         secure_flag = bool(request.is_secure)

#     resp.set_cookie(
#         "user_id",
#         uid,
#         httponly=False,
#         samesite="Lax",
#         secure=secure_flag,
#     )
#     return uid, resp


# # -------------------------------------------------------------------
# # Vectorstore management (per-user)
# # -------------------------------------------------------------------

# @app.get("/api/vectorstores")
# def list_user_indices():
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)
#     mfile = Path("data") / "users" / user_id / "manifest.json"
#     out = {"ok": True, "active_doc_id": None, "docs": []}
#     if mfile.exists():
#         try:
#             m = json.loads(mfile.read_text())
#             out["active_doc_id"] = m.get("active_doc_id")
#             for doc_id, info in (m.get("docs") or {}).items():
#                 out["docs"].append({"doc_id": doc_id, **info})
#         except Exception as e:
#             return _json_response_with_cookie(resp, {"ok": False, "error": str(e)}, 500)
#     return _json_response_with_cookie(resp, out, 200)


# @app.post("/api/active_index")
# def set_active_index():
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)
#     body = request.get_json(force=True) or {}
#     doc_id = body.get("doc_id")
#     if not doc_id:
#         return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id required"}, 400)
#     mfile = Path("data") / "users" / user_id / "manifest.json"
#     if not mfile.exists():
#         return _json_response_with_cookie(
#             resp, {"ok": False, "error": "No documents for this user"}, 404
#         )
#     m = json.loads(mfile.read_text())
#     if doc_id not in (m.get("docs") or {}):
#         return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id not found"}, 404)
#     m["active_doc_id"] = doc_id
#     mfile.write_text(json.dumps(m))
#     return _json_response_with_cookie(resp, {"ok": True, "active_doc_id": doc_id}, 200)


# # -------------------------------------------------------------------
# # Static / uploads
# # -------------------------------------------------------------------

# @app.route("/", methods=["GET"])
# def root():
#     return render_template("index.html")


# @app.route("/uploads/<path:filename>", methods=["GET"])
# def serve_upload(filename):
#     return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)


# @app.get("/api/uploads")
# def api_uploads():
#     """
#     List uploaded files for THIS user only (per-user folder).
#     """
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)
#     user_dir = os.path.join(UPLOAD_DIR, user_id)
#     files = []
#     try:
#         if os.path.isdir(user_dir):
#             for name in os.listdir(user_dir):
#                 path = os.path.join(user_dir, name)
#                 if os.path.isfile(path):
#                     files.append(
#                         {
#                             "filename": name,
#                             "url": f"/uploads/{user_id}/{name}",
#                             "size": os.path.getsize(path),
#                         }
#                     )
#     except Exception as e:
#         logger.error(f"List uploads error: {e}")
#         return _json_response_with_cookie(resp, {"files": [], "error": str(e)}, 200)
#     files.sort(key=lambda x: x["filename"], reverse=True)
#     return _json_response_with_cookie(resp, {"files": files}, 200)


# # -------------------------------------------------------------------
# # Identity / quota
# # -------------------------------------------------------------------

# @app.get("/api/me")
# def whoami():
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)
#     return _json_response_with_cookie(resp, {"user_id": user_id}, 200)


# @app.get("/api/quota")
# def api_quota():
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)
#     payload = get_user_quota_status(user_id)
#     return _json_response_with_cookie(resp, payload, 200)


# # -------------------------------------------------------------------
# # Upload + ingest
# # -------------------------------------------------------------------

# @app.post("/api/upload")
# def api_upload():
#     """Accept PDFs/images/txt, save to /uploads/{user_id}, ingest, return URL + doc metadata."""
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)

#     if "file" not in request.files:
#         return _json_response_with_cookie(resp, {"status": "error", "error": "No file part"}, 400)
#     file = request.files["file"]
#     if not file or not file.filename:
#         return _json_response_with_cookie(resp, {"status": "error", "error": "No file selected"}, 400)
#     if not _allowed(file.filename):
#         return _json_response_with_cookie(
#             resp, {"status": "error", "error": "Unsupported file type"}, 400
#         )

#     try:
#         filename = _unique_filename(file.filename)
#         user_dir = os.path.join(UPLOAD_DIR, user_id)  # per-user folder
#         os.makedirs(user_dir, exist_ok=True)
#         save_path = os.path.join(user_dir, filename)
#         file.save(save_path)
#         logger.info(f"File uploaded: {filename} by user={user_id}")

#         # Ingest per-user (synchronous, but lightweight)
#         try:
#             result = process_file(save_path, user_id=user_id)
#             status = "ingested"
#         except Exception as ing_e:
#             logger.error(f"Ingestion error for {filename}: {ing_e}", exc_info=True)
#             status = "saved_only"
#             result = {}

#         payload = {
#             "status": status,
#             "filename": filename,
#             "url": f"/uploads/{user_id}/{filename}",
#             "doc": result,
#         }
#         return _json_response_with_cookie(resp, payload, 200)

#     except Exception as e:
#         logger.error(f"Upload error: {e}", exc_info=True)
#         return _json_response_with_cookie(resp, {"status": "error", "error": str(e)}, 500)


# # -------------------------------------------------------------------
# # Gemini client & helpers
# # -------------------------------------------------------------------

# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"],
#     http_options=HttpOptions(api_version="v1"),
# )


# def _wants_notes_only(q: str) -> bool:
#     if not q:
#         return False
#     ql = q.lower()
#     triggers = [
#         "from my notes",
#         "based on my notes",
#         "according to my notes",
#         "from my course material",
#         "based on my course material",
#         "use my notes",
#         "use my document",
#         "use my pdf",
#     ]
#     return any(t in ql for t in triggers)


# def _compose_prompt_with_history(prompt: str, history: List[Dict[str, str]]) -> str:
#     """Flatten tiny chat history for simple Gemini prompt."""
#     msgs = []
#     for m in history[-10:]:
#         role = m.get("role", "user")
#         content = (m.get("content") or "").strip()
#         if content:
#             msgs.append(f"{role}: {content}")
#     msgs.append(f"user: {prompt}")
#     return "\n".join(msgs)


# # -------------------------------------------------------------------
# # Ask endpoint (Study + Research, RAG + free LLM)
# # -------------------------------------------------------------------

# @app.post("/ask")
# def ask():
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)

#     try:
#         data = request.get_json(force=True) or {}
#         raw_query = (data.get("query") or data.get("question") or "").strip()
#         chat_id = data.get("chat_id") or "default"
#         client_history = data.get("history") or []
#         images = data.get("images") or []
#         mode = normalize_mode(data.get("mode") or "study")

#         # DEFAULT: no RAG unless requested
#         scope = (data.get("scope") or "none").lower()  # "none" | "active" | "all"

#         logger.info(
#             f"User query: {raw_query or '[no-text]'} "
#             f"(mode={mode}, scope={scope}, user={user_id})"
#         )

#         if not raw_query and not images:
#             return _json_response_with_cookie(
#                 resp,
#                 {"ok": False, "error": "NO_INPUT", "message": "No query or images provided."},
#                 400,
#             )

#         # Merge short client history into server history
#         for m in client_history[-20:]:
#             if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
#                 content = (m.get("content") or "").strip()
#                 if content:
#                     HISTORY[chat_id].append({"role": m["role"], "content": content})

#         # Current user turn
#         HISTORY[chat_id].append(
#             {"role": "user", "content": raw_query or "[Image(s) only]"}
#         )

#         # Quota (global)
#         if not user_global_ok_and_bump(user_id):
#             status = get_user_quota_status(user_id)
#             return _json_response_with_cookie(
#                 resp,
#                 {
#                     "ok": False,
#                     "error": "USER_QUOTA_EXCEEDED",
#                     "message": "You’ve reached today’s limit for your account.",
#                     "quota": status,
#                 },
#                 429,
#             )

#         # Decide answering mode
#         notes_triggered = _wants_notes_only(raw_query)
#         use_rag = notes_triggered or scope in ("active", "all")

#         if use_rag:
#             logger.info(f"RAG mode engaged (triggered={notes_triggered}, scope={scope})")
#             out = rag_pipeline(
#                 query=raw_query,
#                 mode=mode,
#                 history=list(HISTORY[chat_id]),
#                 images=images,
#                 user_id=user_id,
#                 scope=("active" if notes_triggered and scope == "none" else scope),
#             )
#         else:
#             logger.info("Free LLM mode (no RAG)")
#             prompt = _compose_prompt_with_history(raw_query, list(HISTORY[chat_id]))
#             text, used_model = call_gemini_with_rotation(client, prompt, user_id=user_id)
#             out = {
#                 "answer": text,
#                 "key_points": [],
#                 "follow_up": [],
#                 "chunks_used": 0,
#                 "model_used": used_model,
#             }

#         # Save assistant turn into memory
#         answer_text = (out.get("answer") or "").strip() if isinstance(out, dict) else str(out)
#         if answer_text:
#             HISTORY[chat_id].append({"role": "assistant", "content": answer_text})

#         return _json_response_with_cookie(resp, {"ok": True, **out}, 200)

#     except Exception as e:
#         logger.error(f"Ask endpoint error: {e}", exc_info=True)
#         return _json_response_with_cookie(
#             resp,
#             {
#                 "ok": False,
#                 "title": "Temporarily unavailable",
#                 "answer": f"Generation failed: {str(e)}",
#                 "key_points": [],
#                 "study_tip": "Try again later or simplify your question.",
#                 "follow_up": [],
#             },
#             500,
#         )


# # -------------------------------------------------------------------
# # Debug vectorstore
# # -------------------------------------------------------------------

# from langchain_community.vectorstores import FAISS


# @app.get("/api/debug/vectorstore")
# def debug_vectorstore():
#     """
#     Shows the ACTIVE doc index for THIS user.
#     """
#     resp = make_response()
#     user_id, resp = get_or_set_user_id(resp)
#     mfile = Path("data") / "users" / user_id / "manifest.json"
#     info = {"user_id": user_id, "active_index_path": None, "faiss_ntotal": None}
#     try:
#         if mfile.exists():
#             m = json.loads(mfile.read_text())
#             active = m.get("active_doc_id")
#             if active and active in (m.get("docs") or {}):
#                 path = m["docs"][active]["index_path"]
#                 info["active_index_path"] = path
#                 emb = load_embeddings()
#                 db = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
#                 ntotal = getattr(getattr(db, "index", None), "ntotal", None)
#                 info["faiss_ntotal"] = int(ntotal) if ntotal is not None else None
#     except Exception as e:
#         info["load_error"] = str(e)
#     return _json_response_with_cookie(resp, info, 200)


# # -------------------------------------------------------------------
# # Startup
# # -------------------------------------------------------------------

# if __name__ == "__main__":
#     logger.info(f"Starting UniSync RAG (UI + API) on port {APP_PORT}, debug={DEBUG}")
#     app.run(
#         host="0.0.0.0",
#         port=APP_PORT,
#         debug=DEBUG,
#         use_reloader=False,
#         threaded=False,
#      )

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import time
import uuid
import json
from pathlib import Path
from collections import defaultdict, deque
from typing import Deque, Dict, List

from flask import Flask, request, send_from_directory, render_template, make_response
from werkzeug.utils import secure_filename

from dotenv import load_dotenv
load_dotenv()  # <-- load .env BEFORE importing rag/utils/etc.

from google import genai
from google.genai.types import HttpOptions

from rag import rag_pipeline
from ingestion import process_file
from utils import (
    get_logger,
    get_user_quota_status,
    user_global_ok_and_bump,
    load_embeddings,
    call_gemini_with_rotation,
)
from langchain_community.vectorstores import FAISS

# App & config


load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
os.makedirs(UPLOAD_DIR, exist_ok=True)

APP_PORT = int(os.getenv("PORT", "5000"))
DEBUG = os.getenv("DEBUG", "true").lower() == "true"

app = Flask(__name__, template_folder=TEMPLATES_DIR)
logger = get_logger(__name__)

# Modes & naming
AI_NAME = os.getenv("AI_NAME", "Janus-AI")
DEFAULT_MODE = (os.getenv("DEFAULT_MODE") or "study").lower()
MODE_ALIASES = {
    "study": "study",
    "basic": "study",
    "auto": "study",
    "research": "research",
    "advanced": "research",
    "adv": "research",
    "deep": "research",
}


def normalize_mode(value: str) -> str:
    return MODE_ALIASES.get((value or DEFAULT_MODE).lower(), "study")


# Simple in-memory chat history per chat_id
HISTORY: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=12))


# Helpers


ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}


def _allowed(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS


def _json_response_with_cookie(resp, payload: dict, status: int = 200):
    """Attach JSON to an existing response (that may already have Set-Cookie)."""
    resp.set_data(json.dumps(payload))
    resp.headers["Content-Type"] = "application/json"
    resp.status_code = status
    return resp


def _unique_filename(filename: str) -> str:
    base = secure_filename(os.path.splitext(filename)[0]) or "file"
    ext = os.path.splitext(filename)[1].lower()
    stamp = int(time.time() * 1000)
    return f"{base}_{stamp}{ext}"


def get_or_set_user_id(resp=None):
    """
    Prefer header X-User-Id; else cookie user_id. If missing, create one.
    """
    uid = request.headers.get("X-User-Id") or request.cookies.get("user_id")
    if uid:
        return uid, resp

    uid = str(uuid.uuid4())
    if resp is None:
        resp = make_response()

    env_override = os.getenv("COOKIE_SECURE")
    if env_override is not None:
        secure_flag = env_override.lower() == "true"
    else:
        secure_flag = bool(request.is_secure)

    resp.set_cookie(
        "user_id",
        uid,
        httponly=False,
        samesite="Lax",
        secure=secure_flag,
    )
    return uid, resp


def _wants_notes_only(q: str) -> bool:
    if not q:
        return False
    ql = q.lower()
    triggers = [
        "from my notes",
        "based on my notes",
        "according to my notes",
        "from my course material",
        "based on my course material",
        "use my notes",
        "use my document",
        "use my pdf",
        "use my uploads",
        "use my course material",
    ]
    return any(t in ql for t in triggers)



# Vectorstore management (per-user)


@app.get("/api/vectorstores")
def list_user_indices():
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)
    mfile = Path("data") / "users" / user_id / "manifest.json"
    out = {"ok": True, "active_doc_id": None, "docs": []}
    if mfile.exists():
        try:
            m = json.loads(mfile.read_text())
            out["active_doc_id"] = m.get("active_doc_id")
            for doc_id, info in (m.get("docs") or {}).items():
                out["docs"].append({"doc_id": doc_id, **info})
        except Exception as e:
            logger.error(f"Error reading manifest for user {user_id}: {e}")
            return _json_response_with_cookie(resp, {"ok": False, "error": str(e)}, 500)
    return _json_response_with_cookie(resp, out, 200)


@app.post("/api/active_index")
def set_active_index():
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)
    body = request.get_json(force=True) or {}
    doc_id = body.get("doc_id")
    if not doc_id:
        return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id required"}, 400)

    mfile = Path("data") / "users" / user_id / "manifest.json"
    if not mfile.exists():
        return _json_response_with_cookie(
            resp, {"ok": False, "error": "No documents for this user"}, 404
        )

    try:
        m = json.loads(mfile.read_text())
        if doc_id not in (m.get("docs") or {}):
            return _json_response_with_cookie(resp, {"ok": False, "error": "doc_id not found"}, 404)
        m["active_doc_id"] = doc_id
        mfile.write_text(json.dumps(m))
    except Exception as e:
        logger.error(f"Error updating manifest for user {user_id}: {e}")
        return _json_response_with_cookie(resp, {"ok": False, "error": str(e)}, 500)

    return _json_response_with_cookie(resp, {"ok": True, "active_doc_id": doc_id}, 200)



# Static / uploads


@app.route("/", methods=["GET"])
def root():
    return render_template("sec.html")


@app.route("/uploads/<path:filename>", methods=["GET"])
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)


@app.get("/api/uploads")
def api_uploads():
    """
    List uploaded files for THIS user only (per-user folder).
    """
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)
    user_dir = os.path.join(UPLOAD_DIR, user_id)
    files = []
    try:
        if os.path.isdir(user_dir):
            for name in os.listdir(user_dir):
                path = os.path.join(user_dir, name)
                if os.path.isfile(path):
                    files.append(
                        {
                            "filename": name,
                            "url": f"/uploads/{user_id}/{name}",
                            "size": os.path.getsize(path),
                        }
                    )
    except Exception as e:
        logger.error(f"List uploads error for user {user_id}: {e}")
        return _json_response_with_cookie(resp, {"files": [], "error": str(e)}, 200)

    files.sort(key=lambda x: x["filename"], reverse=True)
    return _json_response_with_cookie(resp, {"files": files}, 200)



# Identity / quota


@app.get("/api/me")
def whoami():
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)
    return _json_response_with_cookie(resp, {"user_id": user_id}, 200)


@app.get("/api/quota")
def api_quota():
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)
    payload = get_user_quota_status(user_id)
    return _json_response_with_cookie(resp, payload, 200)



# Upload + ingest


@app.post("/api/upload")
def api_upload():
    """Accept PDFs/images/txt, save to /uploads/{user_id}, ingest, return URL + doc metadata."""
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)

    if "file" not in request.files:
        return _json_response_with_cookie(resp, {"status": "error", "error": "No file part"}, 400)
    file = request.files["file"]
    if not file or not file.filename:
        return _json_response_with_cookie(resp, {"status": "error", "error": "No file selected"}, 400)
    if not _allowed(file.filename):
        return _json_response_with_cookie(
            resp, {"status": "error", "error": "Unsupported file type"}, 400
        )

    try:
        filename = _unique_filename(file.filename)
        user_dir = os.path.join(UPLOAD_DIR, user_id)
        os.makedirs(user_dir, exist_ok=True)
        save_path = os.path.join(user_dir, filename)
        file.save(save_path)
        logger.info(f"File uploaded: {filename} by user={user_id}")

        # Ingest per-user
        try:
            result = process_file(save_path, user_id=user_id)
            status = "ingested"
        except Exception as ing_e:
            logger.error(f"Ingestion error for {filename}: {ing_e}", exc_info=True)
            status = "saved_only"
            result = {}

        payload = {
            "status": status,
            "filename": filename,
            "url": f"/uploads/{user_id}/{filename}",
            "doc": result,
        }
        return _json_response_with_cookie(resp, payload, 200)

    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True)
        return _json_response_with_cookie(resp, {"status": "error", "error": str(e)}, 500)



# Ask endpoint (Study + Research, uses Groq via rag_pipeline)


@app.post("/ask")
def ask():
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)

    try:
        data = request.get_json(force=True) or {}
        raw_query = (data.get("query") or data.get("question") or "").strip()
        chat_id = data.get("chat_id") or "default"
        client_history = data.get("history") or []
        images = data.get("images") or []
        mode = normalize_mode(data.get("mode") or "study")
        scope = (data.get("scope") or "none").lower()  # "none" | "active" | "all"

        logger.info(
            f"User query: {raw_query or '[no-text]'} "
            f"(mode={mode}, scope={scope}, user={user_id})"
        )

        if not raw_query and not images:
            return _json_response_with_cookie(
                resp,
                {"ok": False, "error": "NO_INPUT", "message": "No query or images provided."},
                400,
            )

        # Merge short client history into server history
        for m in client_history[-20:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                content = (m.get("content") or "").strip()
                if content:
                    HISTORY[chat_id].append({"role": m["role"], "content": content})

        # Current user turn
        HISTORY[chat_id].append(
            {"role": "user", "content": raw_query or "[Image(s) only]"}
        )

        # Global quota
        if not user_global_ok_and_bump(user_id):
            status = get_user_quota_status(user_id)
            return _json_response_with_cookie(
                resp,
                {
                    "ok": False,
                    "error": "USER_QUOTA_EXCEEDED",
                    "message": "You’ve reached today’s limit for your account.",
                    "quota": status,
                },
                429,
            )

        # Decide scope for notes
        notes_triggered = _wants_notes_only(raw_query)
        effective_scope = scope
        if notes_triggered and scope == "none":
            effective_scope = "active"  # default to active doc when user says "from my notes"

        logger.info(
            f"Calling rag_pipeline(mode={mode}, scope={effective_scope}, notes_triggered={notes_triggered})"
        )

        out = rag_pipeline(
            query=raw_query,
            mode=mode,
            history=list(HISTORY[chat_id]),
            images=images,
            user_id=user_id,
            scope=effective_scope,
        )

        # Save assistant turn into memory
        if isinstance(out, dict):
            answer_text = (out.get("answer") or "").strip()
        else:
            answer_text = str(out).strip()

        if answer_text:
            HISTORY[chat_id].append({"role": "assistant", "content": answer_text})

        if isinstance(out, dict):
            payload = {"ok": True, **out}
        else:
            payload = {
                "ok": True,
                "title": "Answer",
                "answer": answer_text,
                "key_points": [],
                "citations": [],
                "study_tip": "",
                "follow_up": [],
                "chunks_used": 0,
            }

        return _json_response_with_cookie(resp, payload, 200)

    except Exception as e:
        logger.error(f"Ask endpoint error: {e}", exc_info=True)
        return _json_response_with_cookie(
            resp,
            {
                "ok": False,
                "title": "Temporarily unavailable",
                "answer": f"Generation failed: {str(e)}",
                "key_points": [],
                "study_tip": "Try again later or simplify your question.",
                "follow_up": [],
            },
            500,
        )



# Debug vectorstore


@app.get("/api/debug/vectorstore")
def debug_vectorstore():
    """
    Shows the ACTIVE doc index for THIS user.
    """
    resp = make_response()
    user_id, resp = get_or_set_user_id(resp)
    mfile = Path("data") / "users" / user_id / "manifest.json"
    info = {"user_id": user_id, "active_index_path": None, "faiss_ntotal": None}
    try:
        if mfile.exists():
            m = json.loads(mfile.read_text())
            active = m.get("active_doc_id")
            if active and active in (m.get("docs") or {}):
                path = m["docs"][active]["index_path"]
                info["active_index_path"] = path
                emb = load_embeddings()
                db = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
                ntotal = getattr(getattr(db, "index", None), "ntotal", None)
                info["faiss_ntotal"] = int(ntotal) if ntotal is not None else None
    except Exception as e:
        info["load_error"] = str(e)
    return _json_response_with_cookie(resp, info, 200)



# Startup


if __name__ == "__main__":
    logger.info(f"Starting UniSync RAG (UI + API) on port {APP_PORT}, debug={DEBUG}")
    app.run(
        host="0.0.0.0",
        port=APP_PORT,
        debug=DEBUG,
        use_reloader=False,
        threaded=False,
    )
