import requests
import re
import urllib3
from bs4 import BeautifulSoup
import logging
from difflib import get_close_matches  # ← ADD THIS LINE

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

COLLEGE_WEBSITE = "https://svrec.ac.in"

KEYWORD_PAGE_MAP = [
    (["mission", "vision", "about", "history", "goal", "objective", "values", "established", "founded"],
     ["/college-history.html"]),

    (["cse", "computer science", "software", "computer engineer"],
     ["/about-cse.html"]),

    (["ece", "electronics", "communication"],
     ["/about-ece.html"]),

    (["eee", "electrical"],
     ["/about-eee.html"]),

    (["mechanical", "mech"],
     ["/about-mechanical.html"]),

    (["civil"],
     ["/about-civil.html"]),

    (["mba", "management", "business administration"],
     ["/about-MBA.html"]),

    (["artificial intelligence", "cai", "machine learning", "ai ml"],
     ["/about-cai.html"]),

    (["placement", "recruiter", "company", "salary", "job", "campus", "hire", "package"],
     ["/placement-record.html"]),

    (["event", "fest", "activity", "workshop", "seminar", "cultural", "technical"],
     ["/Updates/Events"]),

    (["circular", "notice", "announcement", "news", "update"],
     ["/Updates/Circulars"]),

    (["programme", "program", "course", "branch", "department", "offered", "admission"],
     ["/programmes-offered.html"]),

    (["contact", "address", "phone", "email", "location", "reach", "helpline"],
     ["/contact.html"]),

    (["alumni", "graduate", "passed out", "old student"],
     ["/alumni.html"]),

    (["grievance", "complaint", "sc", "st", "obc"],
     ["/grievance.html", "/Grievance_sc.html"]),

    (["committee", "cell", "club"],
     ["/committees.html"]),

    (["iqac", "quality", "internal quality"],
     ["/IQAC.html"]),

    (["nba", "naac", "accreditation"],
     ["/nba.html"]),

    (["nirf", "ranking", "national ranking"],
     ["/nirf.html"]),

    (["aicte", "ugc", "jntua", "affiliation", "approved", "recognition"],
     ["/aicte.html", "/ugc.html", "/jntua.html"]),

    (["mou", "collaboration", "tie up", "industry partner", "memorandum"],
     ["/MOU.html", "/mou.html"]),

    (["rti", "right to information"],
     ["/rti.html"]),

    (["audit", "finance", "account", "statement"],
     ["/audit.html"]),

    (["best practice", "initiative", "innovation"],
     ["/bestpractices.html"]),

    (["insight", "magazine", "publication", "journal"],
     ["/insight.html"]),
]


def get_candidate_urls(query: str) -> list:
    query_lower = query.lower()
    urls = []

    # Extract all keywords from the map
    all_keywords = [kw for keywords, _ in KEYWORD_PAGE_MAP for kw in keywords]

    # Fix typos — find close matches for each word in query
    corrected_words = []
    for word in query_lower.split():
        matches = get_close_matches(word, all_keywords, n=1, cutoff=0.8)
        corrected_words.append(matches[0] if matches else word)

    corrected_query = " ".join(corrected_words)

    if corrected_query != query_lower:
        logger.info(f"Typo corrected: '{query_lower}' → '{corrected_query}'")

    # Search using corrected query
    for keywords, paths in KEYWORD_PAGE_MAP:
        if any(kw in corrected_query for kw in keywords):
            for path in paths:
                url = COLLEGE_WEBSITE.rstrip("/") + path
                if url not in urls:
                    urls.append(url)

    if not urls:
        urls.append(COLLEGE_WEBSITE)

    return urls

def scrape_page(url: str, timeout: int = 8):
    try:
        headers  = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        response = requests.get(url, timeout=timeout, headers=headers, verify=False)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header",
                         "aside", "noscript", "iframe", "form"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s{2,}", " ", text)

        # Remove the BOM character that svrec.ac.in adds
        text = text.lstrip("\ufeff").strip()

        logger.info(f"Scraped {url} | {len(text)} chars")
        return text if len(text) > 100 else None

    except requests.exceptions.Timeout:
        logger.warning(f"Timeout: {url}")
    except requests.exceptions.HTTPError as e:
        logger.warning(f"HTTP {e.response.status_code}: {url}")
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed {url}: {e}")
    return None


def smart_scrape(query: str, max_chars: int = 7000):
    """
    Scrape relevant pages for a query.
    Returns (combined_text, scraped_urls).
    """
    candidate_urls  = get_candidate_urls(query)
    collected_texts = []
    scraped_urls    = []
    total_chars     = 0

    logger.info(f"Smart scrape | query='{query}' | targets={candidate_urls}")

    for url in candidate_urls:
        if total_chars >= max_chars:
            break

        page_text = scrape_page(url)
        if page_text:
            remaining = max_chars - total_chars
            chunk     = page_text[:remaining]
            collected_texts.append(f"[Source: {url}]\n{chunk}")
            scraped_urls.append(url)
            total_chars += len(chunk)

    if collected_texts:
        return "\n\n---\n\n".join(collected_texts), scraped_urls

    logger.warning(f"No content found for query='{query}'")
    return None, []


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_queries = [
        "what is college mission",
        "cse department",
        "placement records",
        "contact details",
    ]
    for q in test_queries:
        print(f"\n{'='*50}")
        print(f"Query: {q}")
        text, urls = smart_scrape(q)
        print(f"Scraped from: {urls}")
        print(text[:400] if text else "Nothing found")
