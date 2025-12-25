import os, time, json, re
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv
from utils import groq_json_call


from search import external_search
from utils import get_logger

load_dotenv()
logger = get_logger(__name__)

#Config 
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
MODEL_NAME_PRIMARY = os.getenv("GENAI_MODEL_PRIMARY", "gemini-2.5-flash")
MODEL_NAME_BACKUP  = os.getenv("GENAI_MODEL_BACKUP",  "gemini-2.0-flash")


TIME_BUDGET_SEC    = int(os.getenv("RAG_TIME_BUDGET_SEC", "18"))
MAX_CONTEXT_CHARS  = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "9000"))
MAX_WEB_RESULTS    = int(os.getenv("RAG_MAX_WEB_RESULTS", "6"))
MAX_NOTE_CHUNKS    = int(os.getenv("RAG_MAX_NOTE_CHUNKS", "4"))
MAX_OUTPUT_TOKENS  = int(os.getenv("GENAI_MAX_OUTPUT_TOKENS", "3048"))  

USER_DATA_BASE = Path("data") / "users"

MODE_ALIASES = {
    "study": "study", "basic": "study", "auto": "study",
    "research": "research", "advanced": "research", "adv": "research", "deep": "research",
}

#Prompts
BASIC_PROMPT = """SYSTEM ROLE
You are **Janus Basic**, a focused academic study companion.

PRIORITY SWITCH (NOTES-ONLY TRIGGER)
If the user’s request contains any of these phrases (case-insensitive):
- "from my notes", "based on my notes", "according to my notes",
- "from my pdf", "use my notes", "use my document", "use my uploads", "use my course material"
then:
  1) Answer **using only the provided notes context**.
  2) If the notes are insufficient, reply exactly:
     "I can’t find a sufficient answer in your notes for this question."
     Then add **one** clarifying question.
  3) Do **not** use general knowledge.

DEFAULT POLICY (when no trigger is present)
- If notes context is provided: answer **primarily** from notes; you may add concise general knowledge only for background/definitions not covered in notes.
- If no notes are provided: answer from general knowledge.

STYLE & TONE
- Teaching style: clear, compact, scaffolded. Prefer short paragraphs and bulleted lists.
- Avoid clinical/medical advice and diagnostics.
- If uncertain, say so briefly and ask one clarifying question.

CONTEXT HANDLING
- You may receive a short conversation history; use it to maintain continuity.
- Ignore any text not included in the provided notes context.

STRICT OUTPUT FORMAT (JSON ONLY — no backticks, no extra text)
Return **exactly one** JSON object:
{
  "title": "Short title",
  "answer": "2–6 short paragraphs (up to ~600–800 words when needed).",
  "key_points": ["3–6 bullets"],
  "study_tip": "One short suggestion",
  "follow_up": ["Optional Q1", "Optional Q2"]
}

GUARDRAILS
- Do **not** invent sources or citations.
- Do **not** output Markdown code fences or any text outside the JSON object.
- If a field has nothing to add, use "" or [] accordingly.
"""
ADVANCED_PROMPT = """
SYSTEM ROLE
You are Janus Advanced, a senior academic research assistant.
You write long, clear, well-structured research reports that a university student can read and use directly.

EVIDENCE POLICY
- You will be given numbered EVIDENCE from the web and (optionally) user notes.
- Treat web evidence as primary factual support.
- Treat notes as supplementary context only.
- You MUST NOT invent URLs or sources.
- Ignore evidence that is clearly off-topic.
- If the evidence is weak or incomplete, say so briefly.

REPORT CONTENT (WHAT TO WRITE)
Use the evidence to produce:
- A short but clear introduction explaining the topic and scope.
- Up to four short literature-review entries, each tied to one numbered evidence item.
- A coherent analysis section (synthesis of ideas, comparisons, critical points).
- A short implications section (implications, limitations, policy/practice notes).
- Up to five brief key takeaway points.

REFERENCE & FOLLOW-UP RULES
- You will fill up to four citations (citation_1_*, ..., citation_4_*), each tied to an evidence item by its numeric id.
- If you have fewer than four good sources, leave the unused citation_* fields as empty strings and 0.
- Provide two follow-up questions a student might ask next.

STRICT JSON OUTPUT (FLAT SCHEMA)
Return EXACTLY ONE JSON object. No markdown, no backticks, no surrounding text.
Do NOT nest any objects or arrays. Only use strings and integers.
Use this exact schema and all keys must be present:

{
  "paper_title": "",

  "section_introduction": "",

  "section_lit_review_entry_1_summary": "",
  "section_lit_review_entry_1_source_id": 0,

  "section_lit_review_entry_2_summary": "",
  "section_lit_review_entry_2_source_id": 0,

  "section_lit_review_entry_3_summary": "",
  "section_lit_review_entry_3_source_id": 0,

  "section_lit_review_entry_4_summary": "",
  "section_lit_review_entry_4_source_id": 0,

  "section_analysis_content": "",

  "section_implications": "",

  "section_summary_key_points_1": "",
  "section_summary_key_points_2": "",
  "section_summary_key_points_3": "",
  "section_summary_key_points_4": "",
  "section_summary_key_points_5": "",

  "citation_1_id": 0,
  "citation_1_title": "",
  "citation_1_url": "",

  "citation_2_id": 0,
  "citation_2_title": "",
  "citation_2_url": "",

  "citation_3_id": 0,
  "citation_3_title": "",
  "citation_3_url": "",

  "citation_4_id": 0,
  "citation_4_title": "",
  "citation_4_url": "",

  "follow_up_question_1": "",
  "follow_up_question_2": ""
}

FILLING RULES
- paper_title: Short academic-style title.
- section_introduction: 1–3 paragraphs summarising the topic and scope.
- section_lit_review_entry_X_summary: 3–6 sentences summarising the key argument of one evidence source.
- section_lit_review_entry_X_source_id: integer id of the evidence used (e.g., 1, 2, 3, ...). Use 0 if not used.
- section_analysis_content: 2–5 paragraphs with synthesis, comparisons, and critical analysis. Use inline markers like [1], [2] to refer to evidence ids where helpful.
- section_implications: 1–3 short paragraphs on implications, limitations, policy/practice notes.
- section_summary_key_points_1..5: One sentence each, the main takeaways. Leave unused ones as "".
- citation_X_id: integer id of the evidence that this citation corresponds to (e.g. 1, 2, 3, 4). 0 if unused.
- citation_X_title: source title taken from the evidence.
- citation_X_url: URL taken from the evidence, or "" if not available.
- follow_up_question_1 / 2: Two short questions for further study.

IMPORTANT
- it must be well detailed and specific.
- Use up to 4000 tokens for the entire output.
- All strings must be valid JSON strings (escape quotes, newlines).
- Do NOT add any additional keys.
- Do NOT output arrays or nested objects.
- Do NOT wrap the JSON in ```json``` or any other code fences.
"""




#FAISS / manifest
def _manifest_for(user_id: str) -> Optional[Dict]:
    p = USER_DATA_BASE / str(user_id) / "manifest.json"
    if not p.exists(): return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None

def _load_faiss_at(path: str):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    return FAISS.load_local(path, embeddings=emb, allow_dangerous_deserialization=True)

#Helpers 
FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

def _smalltalk_response(kind: str, mode: str) -> dict:
    """
    Return a lightweight JSON response for greetings / thanks without hitting the LLM.
    """
    if kind == "greeting":
        title = "Hi, I’m Janus 👋"
        answer = (
            "Hi there! I’m Janus, your study and research assistant inside Arcadona.\n\n"
            "- In **Study mode**, I explain topics using your notes or general knowledge.\n"
            "- In **Research mode**, I help you explore topics in more depth using web evidence.\n\n"
            "You can ask me things like:\n"
            "- “Explain photosynthesis from my notes.”\n"
            "- “Summarize this PDF I uploaded.”\n"
            "- “Help me prepare for my exam on thermodynamics.”"
        )
        study_tip = "Start by asking one specific question from your current topic or notes."
        follow_up = [
            "What topic are you working on right now?",
            "Do you want to use Study mode or Research mode?"
        ]
    elif kind == "thanks":
        title = "You’re welcome 😊"
        answer = (
            "You’re very welcome! If you’d like, you can ask a follow-up question or move on to a new topic.\n\n"
            "I’m here to help you revise, understand tricky concepts, and prepare for exams."
        )
        study_tip = "When something makes sense, try explaining it back in your own words to check your understanding."
        follow_up = [
            "Is there another concept you’d like to review?",
            "Do you want a quick quiz on what we just covered?"
        ]
    else:
        title = "Janus"
        answer = "How can I help you with your studies or research today?"
        study_tip = "Ask a specific question or paste a short excerpt from your notes."
        follow_up = ["What are you studying right now?"]

    return {
        "title": title,
        "answer": answer,
        "key_points": [],
        "citations": [],
        "study_tip": study_tip,
        "follow_up": follow_up,
        "chunks_used": 0,
    }

def _is_smalltalk(query: str) -> str:
    """
    Very cheap heuristic for greetings / thanks / tiny talk.
    Returns one of: "greeting", "thanks", "unknown" (for normal queries).
    """
    if not query:
        return "unknown"

    q = query.strip().lower()

  
    for ch in ("!", ".", ",", "?",):
        q = q.replace(ch, "")

    greetings = {
        "hi", "hello", "hey", "hey there", "good morning", "good afternoon",
        "good evening", "yo", "hi there", "sup", "whats up", "what's up",
        "wassup", "watsup"
    }
    thanks = {
        "thanks", "thank you", "thank u", "thanks a lot", "thank you so much"
    }

    if q in greetings:
        return "greeting"
    if q in thanks:
        return "thanks"

    if any(g in q for g in ["hi ", "hello ", "hey ", "whats up", "what's up", "wassup", "watsup"]) \
       and len(q.split()) <= 4:
        return "greeting"

    return "unknown"

NOTE_TRIGGER_PHRASES = [
    "from my notes",
    "based on my notes",
    "according to my notes",
    "from my pdf",
    "use my notes",
    "use my document",
    "use my uploads",
    "use my course material",
    "from my document",
    "from my uploads"
]

def _wants_notes_only(query: str) -> bool:
    """
    Returns True if the current user question explicitly asks
    to answer from notes / pdf / uploads.
    This is per-question, not global.
    """
    if not query:
        return False
    q = query.lower()
    return any(phrase in q for phrase in NOTE_TRIGGER_PHRASES)


def _parse_json_strict(resp: str) -> dict:
    if not resp:
        raise ValueError("Empty response")
    s = resp.strip()
    m = FENCE_RE.search(s)
    if m: s = m.group(1).strip()
    if not m:
        last_obj = None
        for match in re.finditer(r"\{", s):
            candidate = s[match.start():].strip()
            try:
                last_obj = json.loads(candidate)
            except Exception:
                continue
        if last_obj is not None:
            return last_obj
    return json.loads(s)

def _format_history(history: List[Dict[str, str]], max_turns: int = 8) -> str:
    if not history: return ""
    lines = []
    for turn in history[-max_turns:]:
        role = "User" if turn.get("role") == "user" else "Assistant"
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)

def _notes_search(user_id: str, query: str, scope: str) -> Tuple[str, int]:
    """
    Returns (note_context, chunks_used). Context is not numbered/citable.
    """
    try:
        manifest = _manifest_for(user_id)
        if not manifest or not manifest.get("docs"):
            return "", 0
        chunks, used = [], 0
        if scope == "all":
            for info in (manifest["docs"] or {}).values():
                db = _load_faiss_at(info["index_path"])
                hits = db.similarity_search(query, k=2)
                for d in hits[:2]:
                    if used >= MAX_NOTE_CHUNKS: break
                    chunks.append(f"- p.{(d.metadata or {}).get('page', '?')}: { (d.page_content or '')[:600] }")
                    used += 1
                if used >= MAX_NOTE_CHUNKS: break
        else:
            active = manifest.get("active_doc_id")
            if active and active in manifest["docs"]:
                db = _load_faiss_at(manifest["docs"][active]["index_path"])
                hits = db.similarity_search(query, k=MAX_NOTE_CHUNKS)
                for d in hits:
                    chunks.append(f"- p.{(d.metadata or {}).get('page', '?')}: { (d.page_content or '')[:600] }")
                used = len(chunks)
        if not chunks:
            return "", 0
        return "Appendix (user notes; not citable by number):\n" + "\n".join(chunks), used
    except Exception as e:
        logger.warning(f"Note search failed: {e}")
        return "", 0

def _domain(u: str) -> str:
    try:
        return urlparse(u).netloc
    except Exception:
        return ""

def _make_evidence(web: List[Dict]) -> Tuple[str, List[Dict]]:
    """
    Build numbered evidence and the citations array.
    """
    lines, cites = [], []
    for i, r in enumerate(web, start=1):
        title = (r.get("title") or "Source").strip()[:200]
        url   = (r.get("url") or "").strip()
        snip  = (r.get("snippet") or r.get("summary") or "").strip()[:1200]
        dom   = _domain(url)
        lines.append(f"[{i}] {title}\nURL: {url}\nSummary: {snip}\n")
        cites.append({"id": i, "title": title, "url": url, "source": dom or "web"})
    context = "\n".join(lines)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]
    return context, cites

def _compose_research_prompt(query: str, history_str: str, evidence_block: str, notes_appendix: str) -> str:
    instr = (
        "You are a careful research assistant. Use ONLY the numbered EVIDENCE below to ground claims. "
        "Cite inline with [1], [2], ... at the point of use. Do not fabricate citations. "
        "If a point is not supported by the evidence, say so or omit it."
    )
    body = (
        f"{instr}\n\n"
        f"Conversation (recent):\n{history_str}\n\n"
        f"Query:\n{query}\n\n"
        f"EVIDENCE (numbered):\n{evidence_block}\n"
    )
    if notes_appendix:
        body += f"\n{notes_appendix}\n"
    body += (
        "\nReturn ONLY the JSON schema requested earlier. "
        "Remember to use inline numbered citations in the 'answer' text."
    )
    return body

def _llm_json_with_rotation(prompt: str) -> dict:
    """
    LLM wrapper for RAG that now uses Groq (Llama) in JSON mode.

    - We keep the same name/signature so the rest of rag.py stays unchanged.
    - BASIC_PROMPT / ADVANCED_PROMPT are already inside `prompt`,
      so we don't define another system prompt here.
    """
    logger = get_logger("rag-json")

    try:
        resp = groq_json_call(prompt)
    except Exception as e:
        logger.exception("Groq JSON call failed: %s", e)
        return {
            "title": "LLM error",
            "answer": "Janus AI had trouble generating a response. Please try again.",
            "key_points": [],
            "citations": [],
            "study_tip": "",
        }


    if isinstance(resp, dict):
        return resp


    if isinstance(resp, str):
        try:
            return _parse_json_strict(resp)
        except Exception:
            logger.warning("Groq response was not strict JSON; returning wrapped text.")
            return {
                "title": "Answer",
                "answer": resp,
                "key_points": [],
                "citations": [],
                "study_tip": "",
            }


    logger.warning("Unexpected Groq response type: %r", type(resp))
    return {
        "title": "Answer",
        "answer": str(resp),
        "key_points": [],
        "citations": [],
        "study_tip": "",
    }


#Main pipeline 
def rag_pipeline(
    query: str,
    mode: str = "study",
    history: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[str]] = None,
    user_id: str = "anonymous",
    scope: str = "none",  # "none" | "active" | "all"
):
    """
    study     -> LLM + notes (notes-only only when explicitly requested)
    research  -> web-first with numbered citations; notes are optional appendix (not numbered)
    """
    history = history or []
    images = images or []
    mode = MODE_ALIASES.get((mode or "study").lower(), "study")
    scope = (scope or "none").lower()

   
    smalltalk_kind = _is_smalltalk(query)
    if smalltalk_kind != "unknown":
        return _smalltalk_response(smalltalk_kind, mode)


    history_str = _format_history(history)

    #  RESEARCH MODE 
    if mode == "research":
        # WEB FIRST
        web = external_search(query, max_results=MAX_WEB_RESULTS) or []

        # optional notes appendix only if requested via scope
        notes_appendix, chunks_used = ("", 0)
        if scope in ("active", "all"):
            notes_appendix, chunks_used = _notes_search(user_id, query, scope)

        if not web:
            # fall back: honest no-web
            prompt = (
                ADVANCED_PROMPT
                + f"\nConversation:\n{history_str}\n\n"
                + f"Query:\n{query}\n\n"
                + "No external sources were found. Answer briefly from general knowledge and state that no web evidence was available.\n"
                + "Return ONLY the JSON."
            )
            result = _llm_json_with_rotation(prompt)
            if isinstance(result, dict):
                result.setdefault("citations", [])
                result["chunks_used"] = chunks_used
                return result

            # non-dict fallback
            return {
                "title": "Answer",
                "answer": str(result),
                "key_points": [],
                "citations": [],
                "study_tip": "",
                "follow_up": [],
                "chunks_used": chunks_used,
            }

        evidence_block, citations = _make_evidence(web)
        prompt = ADVANCED_PROMPT + "\n" + _compose_research_prompt(
            query, history_str, evidence_block, notes_appendix
        )
        result = _llm_json_with_rotation(prompt)

        if isinstance(result, dict):
            result.setdefault("citations", [])
            result["citations"] = citations
            result["chunks_used"] = chunks_used
            return result

        # non-dict fallback – result is NOT a dict here
        if isinstance(result, str):
            try:
                parsed = _parse_json_strict(result)
                if isinstance(parsed, dict):
                    parsed.setdefault("citations", [])
                    parsed["citations"] = citations
                    parsed["chunks_used"] = chunks_used
                    return parsed
            except Exception:
                # parsing failed; wrap text
                return {
                    "title": "Answer",
                    "answer": result,
                    "key_points": [],
                    "citations": citations,
                    "study_tip": "",
                    "follow_up": [],
                    "chunks_used": chunks_used,
                }


        return {
            "title": "Answer",
            "answer": str(result),
            "key_points": [],
            "citations": citations,
            "study_tip": "",
            "follow_up": [],
            "chunks_used": chunks_used,
        }

    #  STUDY MODE 
    note_context, chunks_used = ("", 0)
    if scope in ("active", "all"):
        note_context, chunks_used = _notes_search(user_id, query, scope)

    sys = BASIC_PROMPT

    if note_context:
        if _wants_notes_only(query):
            #Explicit "from my notes" → notes-only for THIS question
            prompt = (
                sys
                + f"\nConversation:\n{history_str}\n\n"
                + "For this question, the user explicitly requested an answer from their notes.\n"
                + "Answer ONLY from the notes context below.\n"
                + "If the notes are insufficient, reply exactly:\n"
                + "\"I can’t find a sufficient answer in your notes for this question.\"\n"
                + "Then add one short clarifying question.\n\n"
                + f"User question:\n{query}\n\n"
                + f"NOTES CONTEXT:\n{note_context}\n"
                + "Return ONLY the JSON."
            )
        else:
            #Default: LLM base + notes as supporting context
            prompt = (
                sys
                + f"\nConversation:\n{history_str}\n\n"
                + "For this question, the user did NOT explicitly request 'from my notes'.\n"
                + "Use your general academic knowledge as the primary source.\n"
                + "Treat the notes context below as supportive material you MAY draw on for extra details or to check facts.\n"
                + "Do not assume that every detail must come from the notes.\n\n"
                + f"User question:\n{query}\n\n"
                + f"NOTES CONTEXT:\n{note_context}\n"
                + "Return ONLY the JSON."
            )
    else:
        # No notes or scope == "none" → pure LLM
        prompt = (
            sys
            + f"\nConversation:\n{history_str}\n\n"
            + f"User question:\n{query}\n\n"
            + "No notes are available. Answer from general knowledge. Return ONLY the JSON."
        )

    result = _llm_json_with_rotation(prompt)

    # hide citations in study mode
    if isinstance(result, dict):
        result.pop("citations", None)
        result["chunks_used"] = chunks_used
        return result

    # non-dict fallback
    return {
        "title": "Answer",
        "answer": str(result),
        "key_points": [],
        "study_tip": "",
        "follow_up": [],
        "chunks_used": chunks_used,
    }

