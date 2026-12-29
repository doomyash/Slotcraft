"""SlotCraft — Live College Timetable Curator Backend (FastAPI).

Searches the live internet for ANY college's official website, branch/year
curriculum, elective course codes, and latest master timetable PDF/HTML, then
curates conflict-free weekly schedules ranked by student preferences.
"""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover
    DDGS = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None
    genai_types = None

APP_DIR = Path(__file__).resolve().parent.parent
FRONTEND_INDEX = APP_DIR / "frontend" / "index.html"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(title="SlotCraft Live Timetable Curator API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class DiscoverCollegeRequest(BaseModel):
    college: str
    branch: Optional[str] = None
    year: Optional[int] = None


class FetchCoursesRequest(BaseModel):
    college: str
    domain: str
    branch: str
    year: int
    semester: str = "Spring"
    curriculum_urls: List[str] = Field(default_factory=list)


class LookupCourseRequest(BaseModel):
    college: str
    domain: str
    course_name: str


class CourseItem(BaseModel):
    code: str
    name: str
    dept: str = "GEN"
    credits: int = 3
    is_core: bool = True


class Preferences(BaseModel):
    earliest: float = 9.0
    latest: float = 18.0
    free_days: List[str] = Field(default_factory=list)
    lunch: bool = True
    lunch_start: float = 13.0
    lunch_end: float = 14.0
    compact: bool = True
    no_fri_pm: bool = True
    include_labs: bool = True


class FetchTimetableRequest(BaseModel):
    college: str
    domain: str
    branch: str
    year: int
    semester: str = "Spring"
    courses: List[CourseItem]
    timetable_urls: List[str] = Field(default_factory=list)
    preferences: Preferences = Field(default_factory=Preferences)


# ---------------------------------------------------------------------------
# Web Search, Download & Extraction Helpers
# ---------------------------------------------------------------------------
def _require_gemini() -> Any:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add "
                "your key to enable live PDF/HTML curriculum and timetable parsing."
            ),
        )
    if genai is None:
        raise HTTPException(
            status_code=500, detail="google-genai package is not installed."
        )
    return genai.Client(api_key=GEMINI_API_KEY)


def web_search(query: str, max_results: int = 8) -> List[Dict[str, str]]:
    if DDGS is None:
        raise HTTPException(
            status_code=500, detail="ddgs package is not installed."
        )
    results: List[Dict[str, str]] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("href", ""),
                        "snippet": item.get("body", ""),
                    }
                )
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Live web search failed: {exc}"
        )
    return results


def infer_domain(urls: List[str]) -> str:
    for u in urls:
        host = urlparse(u).netloc.lower()
        if not host:
            continue
        # Prefer academic domains (.ac.in, .edu, .edu.in, etc.)
        if any(t in host for t in (".ac.", ".edu", ".org")):
            parts = host.split(".")
            if len(parts) >= 3 and parts[-2] in ("ac", "edu", "co", "org", "gov"):
                return ".".join(parts[-3:])
            return ".".join(parts[-2:])
    if urls:
        return urlparse(urls[0]).netloc.lower()
    return ""


async def fetch_url_text(url: str, max_chars: int = 35000) -> Tuple[str, List[str]]:
    """Downloads HTML or PDF URL and returns (extracted_text, discovered_pdf_links)."""
    pdf_links: List[str] = []
    async with httpx.AsyncClient(
        headers=HTTP_HEADERS, follow_redirects=True, timeout=22.0, verify=False
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").lower()

        if "pdf" in ctype or url.lower().split("?")[0].endswith(".pdf"):
            if PdfReader is None:
                return "", []
            reader = PdfReader(io.BytesIO(resp.content))
            chunks = []
            for page in reader.pages[:40]:
                chunks.append(page.extract_text() or "")
                if sum(len(c) for c in chunks) > max_chars:
                    break
            return "\n".join(chunks)[:max_chars], []

        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if ".pdf" in href.lower() or "time" in href.lower() or "schedule" in href.lower():
                pdf_links.append(urljoin(url, href))
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
        return text[:max_chars], list(dict.fromkeys(pdf_links))[:15]


def gemini_json(prompt: str) -> Dict[str, Any]:
    client = _require_gemini()
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    raw = (resp.text or "{}").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise HTTPException(
            status_code=502, detail="Could not parse structured JSON from LLM."
        )


# ---------------------------------------------------------------------------
# Constraint Solver (Conflict-Free Weekly Schedule Curator)
# ---------------------------------------------------------------------------
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def slots_overlap(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return a["day"] == b["day"] and a["start"] < b["end"] and b["start"] < a["end"]


def score_schedule(assignments: List[Dict[str, Any]], prefs: Preferences) -> Dict[str, Any]:
    events: List[Dict[str, Any]] = []
    for a in assignments:
        for s in a["section"]["slots"]:
            events.append(
                {
                    "code": a["code"],
                    "name": a["name"],
                    "dept": a["dept"],
                    "credits": a["credits"],
                    "type": a["type"],
                    "section_id": a["section"]["id"],
                    "instructor": a["section"].get("instructor", "Faculty"),
                    "day": s["day"],
                    "start": float(s["start"]),
                    "end": float(s["end"]),
                    "room": s.get("room", "TBA"),
                }
            )

    by_day: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DAYS}
    for e in events:
        if e["day"] in by_day:
            by_day[e["day"]].append(e)
    for d in DAYS:
        by_day[d].sort(key=lambda x: x["start"])

    total_hours = 0.0
    total_gaps = 0.0
    earliest = 24.0
    latest = 0.0
    early_v = 0.0
    late_v = 0.0
    lunch_ok = 0
    fri_v = 0.0
    free_days: List[str] = []
    pref_free = set(prefs.free_days)
    pref_free_hit = 0

    for d in DAYS:
        evs = by_day[d]
        if not evs:
            free_days.append(d)
            if d in pref_free:
                pref_free_hit += 1
            lunch_ok += 1
            continue
        earliest = min(earliest, evs[0]["start"])
        latest = max(latest, evs[-1]["end"])
        lunch_blocked = False
        for i, e in enumerate(evs):
            total_hours += e["end"] - e["start"]
            if e["start"] < prefs.earliest:
                early_v += prefs.earliest - e["start"]
            if e["end"] > prefs.latest:
                late_v += e["end"] - prefs.latest
            if d == "Fri" and prefs.no_fri_pm and e["end"] > 14.0:
                fri_v += e["end"] - max(e["start"], 14.0)
            if e["start"] < prefs.lunch_end and e["end"] > prefs.lunch_start:
                lunch_blocked = True
            if i > 0:
                total_gaps += max(0.0, e["start"] - evs[i - 1]["end"])
        if not lunch_blocked:
            lunch_ok += 1

    if not events:
        return {
            "score": 0,
            "stats": {
                "total_hours": 0,
                "total_gaps": 0,
                "earliest": 0,
                "latest": 0,
                "free_days": [],
                "lunch_ratio": "0/5",
            },
            "events": [],
        }

    window_pen = min(35.0, early_v * 9.0 + late_v * 8.0)
    gap_pen = min(25.0, total_gaps * 3.8) if prefs.compact else min(10.0, total_gaps * 1.2)
    lunch_pen = (5 - lunch_ok) * 7.0 if prefs.lunch else 0.0
    fri_pen = min(16.0, fri_v * 5.0) if prefs.no_fri_pm else 0.0
    free_pen = (len(pref_free) - pref_free_hit) * 10.0 if pref_free else 0.0
    score = max(
        10,
        min(
            100,
            round(100 - window_pen - gap_pen - lunch_pen - fri_pen - free_pen + len(free_days) * 2.5),
        ),
    )

    return {
        "score": score,
        "stats": {
            "total_hours": round(total_hours, 1),
            "total_gaps": round(total_gaps, 1),
            "earliest": earliest,
            "latest": latest,
            "free_days": free_days,
            "lunch_ratio": f"{lunch_ok}/5",
        },
        "events": events,
    }


def solve_timetables(
    parsed_courses: List[Dict[str, Any]], prefs: Preferences, max_results: int = 10
) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    for c in parsed_courses:
        comps = c.get("components") or {}
        for ctype, sections in comps.items():
            ctype_u = ctype.upper()
            if not prefs.include_labs and ctype_u in ("LAB", "TUT"):
                continue
            valid_secs = [s for s in (sections or []) if s.get("slots")]
            if valid_secs:
                groups.append(
                    {
                        "code": c["code"],
                        "name": c.get("name", c["code"]),
                        "dept": c.get("dept", "GEN"),
                        "credits": c.get("credits", 3),
                        "type": ctype_u,
                        "choices": valid_secs,
                    }
                )
    if not groups:
        return []

    groups.sort(key=lambda g: len(g["choices"]))
    placed: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    nodes = 0

    def backtrack(idx: int) -> None:
        nonlocal nodes
        if len(candidates) >= 300 or nodes > 15000:
            return
        nodes += 1
        if idx == len(groups):
            candidates.append(score_schedule(placed, prefs))
            return
        g = groups[idx]
        for sec in g["choices"]:
            clash = False
            for p in placed:
                for s1 in sec["slots"]:
                    for s2 in p["section"]["slots"]:
                        if slots_overlap(s1, s2):
                            clash = True
                            break
                    if clash:
                        break
                if clash:
                    break
            if not clash:
                placed.append({**g, "section": sec})
                backtrack(idx + 1)
                placed.pop()

    backtrack(0)
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:max_results]


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.get("/")
async def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.post("/api/discover-college")
async def discover_college(req: DiscoverCollegeRequest) -> Dict[str, Any]:
    q_official = f"{req.college} official website academic schedule timetable"
    q_branch = (
        f"{req.college} {req.branch} course structure curriculum pdf"
        if req.branch
        else f"{req.college} departments programmes courses"
    )
    official_hits = web_search(q_official, max_results=6)
    branch_hits = web_search(q_branch, max_results=6)
    domain = infer_domain([h["url"] for h in official_hits + branch_hits])
    return {
        "college": req.college,
        "domain": domain,
        "timetable_sources": official_hits,
        "curriculum_sources": branch_hits,
    }


@app.post("/api/fetch-courses")
async def fetch_courses(req: FetchCoursesRequest) -> Dict[str, Any]:
    search_hits = web_search(
        f"site:{req.domain} {req.branch} course structure curriculum semester year {req.year}",
        max_results=6,
    ) if req.domain else []
    urls = list(dict.fromkeys(req.curriculum_urls + [h["url"] for h in search_hits]))[:4]

    corpus_parts: List[str] = []
    used_sources: List[str] = []
    for u in urls:
        try:
            text, _ = await fetch_url_text(u, max_chars=18000)
            if len(text) > 120:
                corpus_parts.append(f"SOURCE: {u}\n{text}")
                used_sources.append(u)
        except Exception:
            continue

    # Always include search snippets as fallback context
    if not corpus_parts:
        snippets = "\n".join(f"- {h['title']} ({h['url']}): {h['snippet']}" for h in search_hits)
        corpus_parts.append(snippets)

    prompt = f"""
You are extracting a real university course curriculum strictly from the provided web content.
College: {req.college} ({req.domain})
Branch: {req.branch}
Year: {req.year} | Semester: {req.semester}

Return ONLY valid JSON matching this schema:
{{
  "courses": [
    {{
      "code": "string (official course code, e.g. CHE 222 or COL106)",
      "name": "string (official course title)",
      "dept": "string (short department code)",
      "credits": 4,
      "is_core": true
    }}
  ],
  "notes": "string explaining anything uncertain or missing"
}}

Do NOT invent courses not supported by the source text.

WEB CONTENT:
{chr(10).join(corpus_parts)[:42000]}
"""
    data = gemini_json(prompt)
    data["sources"] = used_sources or [h["url"] for h in search_hits]
    return data


@app.post("/api/lookup-course")
async def lookup_course(req: LookupCourseRequest) -> Dict[str, Any]:
    query = (
        f"site:{req.domain} {req.course_name} course code"
        if req.domain
        else f"{req.college} {req.course_name} course code"
    )
    hits = web_search(query, max_results=6)
    snippets = "\n".join(f"- {h['title']} ({h['url']}): {h['snippet']}" for h in hits)

    prompt = f"""
Find the official course code(s) for "{req.course_name}" at {req.college} ({req.domain}) from these search results.
Return ONLY valid JSON:
{{
  "matches": [
    {{
      "code": "string",
      "name": "string",
      "dept": "string",
      "credits": 3,
      "source_url": "string"
    }}
  ]
}}
Never fabricate a course code if not present in the results.

SEARCH RESULTS:
{snippets}
"""
    data = gemini_json(prompt)
    data["search_hits"] = hits
    return data


@app.post("/api/fetch-timetable")
async def fetch_timetable(req: FetchTimetableRequest) -> Dict[str, Any]:
    q = (
        f"site:{req.domain} timetable OR \"time table\" {req.semester} 2026 OR 2027"
        if req.domain
        else f"{req.college} latest master timetable {req.semester}"
    )
    hits = web_search(q, max_results=6)
    candidate_urls = list(dict.fromkeys(req.timetable_urls + [h["url"] for h in hits]))

    corpus_parts: List[str] = []
    followed_pdfs: List[str] = []
    for u in candidate_urls[:4]:
        try:
            text, links = await fetch_url_text(u, max_chars=24000)
            if len(text) > 150:
                corpus_parts.append(f"SOURCE: {u}\n{text}")
            followed_pdfs.extend(links[:5])
        except Exception:
            continue

    # Fetch first couple of discovered PDF timetable links
    for pdf_url in list(dict.fromkeys(followed_pdfs))[:3]:
        try:
            text, _ = await fetch_url_text(pdf_url, max_chars=28000)
            if len(text) > 200:
                corpus_parts.append(f"PDF SOURCE: {pdf_url}\n{text}")
        except Exception:
            continue

    course_list_str = "\n".join(
        f"- {c.code}: {c.name} ({c.credits} cr)" for c in req.courses
    )

    prompt = f"""
You are parsing a college's official master timetable to extract weekly timings ONLY for the student's confirmed courses.
College: {req.college} ({req.domain})
Student's confirmed courses:
{course_list_str}

Return ONLY valid JSON:
{{
  "source_release": "string (title/semester of timetable found)",
  "parsed_courses": [
    {{
      "code": "string",
      "name": "string",
      "dept": "string",
      "credits": 4,
      "components": {{
        "LEC": [
          {{
            "id": "L1",
            "instructor": "string",
            "slots": [
              {{"day": "Mon", "start": 9.0, "end": 10.0, "room": "LH-101"}}
            ]
          }}
        ],
        "LAB": []
      }}
    }}
  ],
  "missing_courses": ["list of course codes whose exact timings were not found in the fetched content"],
  "notes": "string"
}}
Rules:
- Use 24-hour decimal floats for start/end (e.g. 9:30 AM = 9.5, 2:00 PM = 14.0).
- Valid days: Mon, Tue, Wed, Thu, Fri.
- Do NOT invent timings if a course does not appear in the fetched timetable text; list it in missing_courses instead.

TIMETABLE CONTENT:
{chr(10).join(corpus_parts)[:52000]}
"""
    extracted = gemini_json(prompt)
    parsed_courses = extracted.get("parsed_courses") or []
    solutions = solve_timetables(parsed_courses, req.preferences, max_results=10)

    return {
        "college": req.college,
        "domain": req.domain,
        "source_release": extracted.get("source_release", "College Timetable"),
        "parsed_courses": parsed_courses,
        "missing_courses": extracted.get("missing_courses", []),
        "notes": extracted.get("notes", ""),
        "sources_checked": candidate_urls[:5] + list(dict.fromkeys(followed_pdfs))[:3],
        "solutions": solutions,
    }
