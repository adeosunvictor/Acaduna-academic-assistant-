import os
import requests
from sentence_transformers import SentenceTransformer, util
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

APIFY_TOKEN = os.getenv("APIFY_API_TOKEN")
TIMEOUT = 10

def rewrite_query(q: str) -> str:
    return " ".join([
        word for word in q.lower().split()
        if word not in {"write", "research", "detailed", "explain", "on", "about"}
    ])


def arxiv_search(query, max_results=3):
    url = f"http://export.arxiv.org/api/query?search_query=all:{query}&start=0&max_results={max_results}"
    try:
        res = requests.get(url, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    results = []
    for entry in res.text.split("<entry>")[1:]:
        title = entry.split("<title>")[1].split("</title>")[0].strip()
        link = entry.split("<id>")[1].split("</id>")[0].strip()
        results.append({"title": title, "url": link, "source": "arXiv"})
    return results

def semantic_scholar_search(query, max_results=3):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    try:
        res = requests.get(url, params={"query": query, "limit": max_results}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    data = res.json()
    out = []
    for p in data.get("data", []):
        pid = p.get("paperId")
        title = p.get("title")
        link = f"https://www.semanticscholar.org/paper/{pid}" if pid else None
        out.append({"title": title, "url": link, "source": "Semantic Scholar"})
    return out

def pubmed_search(query, max_results=3):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    try:
        res = requests.get(url, params={"db": "pubmed", "retmax": max_results, "term": query, "retmode": "json"}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    ids = res.json().get("esearchresult", {}).get("idlist", [])
    return [{"title": f"PubMed Article {pmid}", "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "source": "PubMed"} for pmid in ids]

def crossref_search(query, max_results=3):
    url = "https://api.crossref.org/works"
    try:
        res = requests.get(url, params={"query": query, "rows": max_results}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    items = res.json().get("message", {}).get("items", [])
    out = []
    for item in items:
        title = (item.get("title") or ["No title"])[0]
        doi = item.get("DOI")
        url = f"https://doi.org/{doi}" if doi else None
        out.append({"title": title, "url": url, "source": "CrossRef"})
    return out

def apify_search(query, max_results=3):
    if not APIFY_TOKEN:
        return []
    actor = "apify/duckduckgo-search"
    url = f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"
    try:
        res = requests.post(url, params={"token": APIFY_TOKEN}, json={"queries": [query], "maxResults": max_results}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    data = res.json()
    return [{"title": item.get("title"), "url": item.get("url"), "source": "Web Search"} for item in data]

def openalex_search(query, max_results=3):
    """
    Search OpenAlex for works matching the query.
    Docs: https://api.openalex.org/
    """
    url = "https://api.openalex.org/works"
    try:
        res = requests.get(
            url,
            params={
                "search": query,
                "per-page": max_results,
            },
            timeout=TIMEOUT,
        )
        res.raise_for_status()
    except requests.RequestException:
        return []

    data = res.json()
    out = []
    for w in data.get("results", []):
        title = w.get("display_name") or "Untitled"
        work_id = w.get("id")  
        out.append({
            "title": title,
            "url": work_id,
            "source": "OpenAlex",
        })
    return out

def rerank_results(query: str, results: list, top_k=5):
    if not results:
        return results

    q_emb = embed_model.encode(query, convert_to_tensor=True)

    scored = []
    for r in results:
        text = (r["title"] or "") + " " + (r.get("summary") or "")
        doc_emb = embed_model.encode(text, convert_to_tensor=True)
        sim = util.cos_sim(q_emb, doc_emb).item()
        scored.append((sim, r))

    scored.sort(reverse=True, key=lambda x: x[0])

    filtered = [r for sim, r in scored if sim >= 0.25]

    return filtered[:top_k]


def external_search(query, max_results=5):
    candidates = []

    candidates.extend(semantic_scholar_search(query, max_results=3))
    candidates.extend(openalex_search(query, max_results=3))
    candidates.extend(arxiv_search(query, max_results=3))


    if any(w in query.lower() for w in ["health", "medical", "disease", "biology"]):
        candidates.extend(pubmed_search(query, max_results=3))


    candidates.extend(crossref_search(query, max_results=3))



    if not candidates:
        candidates = apify_search(query, max_results=max_results)

    seen = set()
    dedup = []
    for c in candidates:
        if c["url"] not in seen:
            seen.add(c["url"])
            dedup.append(c)

    query2 = rewrite_query(query)
    ranked = rerank_results(query2, dedup)
    return ranked[:max_results]

