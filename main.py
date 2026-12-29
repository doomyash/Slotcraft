"""SlotCraft — Live College Timetable Curator Backend (FastAPI).

Uses Gemini with native Google Search grounding (no DuckDuckGo scraping blocks
on Render) to discover ANY college's official website, branch/year curriculum,
elective course codes, and latest master timetable PDF/HTML, then curates
conflict-free weekly schedules ranked by student preferences.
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
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None
    genai_types = None

# Supports both flat GitHub layout (main.py + index.html in root)
# and nested layout (backend/main.py + frontend/index.html)
APP_DIR = Path(__file__).resolve().parent
FRONTEND_INDEX = (
    APP_DIR / "index.html"
    if (APP_DIR / "index.html").exists()
    else APP_DIR.parent / "frontend" / "index.html"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(title="SlotCraft Live Timetable Curator API", version="2.0.0")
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
# Request Models
# ---------------------------------------------------------------------------
class DiscoverCollegeRequest(BaseModel):
    college: str
    branch: Optional[str] = None
    year: Optional[int] = None


class FetchCoursesRequest(BaseModel):
    college: str
    domain: str = ""
    branch: str
    year: int
    semester: str = "Spring"
    curriculum_urls: List[str] = Field(default_factory=list)


class LookupCourseRequest(BaseModel):
    college: str
    domain: str = ""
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
    domain: str = ""
    branch: str
    year: int
    semester: str = "Spring"
    courses: List[CourseItem]
    timetable_urls: List[str] = Field(default_factory=list)
    preferences: Preferences = Field(default_factory=Preferences)


# ---------------------------------------------------------------------------
# Gemini Google Search Grounding + PDF/HTML Fetching
# ---------------------------------------------------------------------------
def _require_gemini() -> Any:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not set in Render Environment Variables.",
        )
    if genai is None:
        raise HTTPException(
            status_code=500, detail="google-genai package is not installed."
        )
    return genai.Client(api_key=GEMINI_API_KEY)


def gemini_search_and_json(prompt: str, use_search: bool = True) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Calls Gemini with optional live Google Search grounding and returns (json_data, sources)."""
    client = _require_gemini()
    cfg_kwargs: Dict[str, Any] = {"temperature": 0.1}
    if use_search:
        cfg_kwargs["tools"] = [genai_types.Tool(google_search=genai_types.GoogleSearch())]
    else:
        cfg_kwargs["response_mime_type"] = "application/json"

    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(**cfg_kwargs),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}")

    # Collect grounding source URLs if Google Search was used
    sources: List[Dict[str, str]] = []
    try:
        cand = resp.candidates[0]
        gm = getattr(cand, "grounding_metadata", None)
        if gm and getattr(gm, "grounding_chunks", None):
            for ch in gm.grounding_chunks:
                web = getattr(ch, "web", None)
                if web and getattr(web, "uri", None):
                    sources.append(
                        {"title": getattr(web, "title", "") or "", "url": web.uri, "snippet": ""}
                    )
    except Exception:
        pass

    raw = (resp.text or "{}").strip()
    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise HTTPException(
                status_code=502,
                detail="Could not parse structured JSON from search response.",
            )
        data = json.loads(match.group(0))
    return data, sources


BLOCKED_DOMAINS = (
    # Wikis & encyclopedias
    "wikipedia.org", "wikimedia.org", "wikidata.org", "britannica.com",
    # College aggregator & review portals
    "shiksha.com", "collegedunia.com", "careers360.com", "getmyuni.com",
    "collegepravesh.com", "collegedekho.com", "zollege.in", "jagranjosh.com",
    "leverageedu.com", "prep4iiser.com", "topuniversities.com", "niche.com",
    "sarvgyan.com", "fresherslive.com", "embibe.com", "byjus.com",
    "vedantu.com", "unacademy.com", "scribd.com", "coursehero.com",
    "studocu.com", "slideshare.net", "academia.edu", "researchgate.net",
    # Q&A, forums, blogs & social
    "quora.com", "reddit.com", "medium.com", "wordpress.com", "blogspot.com",
    "linkedin.com", "facebook.com", "instagram.com", "youtube.com",
    "twitter.com", "x.com", "pinterest.com",
)


def is_official_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    if not host or any(b in host for b in BLOCKED_DOMAINS):
        return False
    return True


def infer_domain(urls: List[str]) -> str:
    clean = [u for u in urls if is_official_url(u)]
    for u in clean:
        host = urlparse(u).netloc.lower()
        if any(t in host for t in (".ac.", ".edu", ".res.in")):
            parts = host.split(".")
            if len(parts) >= 3 and parts[-2] in ("ac", "edu", "co", "res", "gov"):
                return ".".join(parts[-3:])
            return ".".join(parts[-2:])
    return urlparse(clean[0]).netloc.lower() if clean else ""


async def fetch_url_text(url: str, max_chars: int = 30000) -> Tuple[str, List[str]]:
    """Downloads HTML or PDF URL and returns (text, discovered_pdf_links)."""
    pdf_links: List[str] = []
    async with httpx.AsyncClient(
        headers=HTTP_HEADERS, follow_redirects=True, timeout=20.0, verify=False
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
            if any(k in href.lower() for k in (".pdf", "timetable", "time-table", "schedule")):
                pdf_links.append(urljoin(url, href))
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
        return text[:max_chars], list(dict.fromkeys(pdf_links))[:12]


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

    total_hours = total_gaps = early_v = late_v = fri_v = 0.0
    earliest, latest, lunch_ok, pref_free_hit = 24.0, 0.0, 0, 0
    free_days: List[str] = []
    pref_free = set(prefs.free_days)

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
        for ctype, sections in (c.get("components") or {}).items():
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
            clash = any(
                slots_overlap(s1, s2)
                for p in placed
                for s1 in sec["slots"]
                for s2 in p["section"]["slots"]
            )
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
    prompt = f"""
Use Google Search to find ONLY the OFFICIAL university domain pages (such as doaa, acad, academics, registrar, or department pages on .ac.in / .edu — NEVER Wikipedia, Shiksha, Collegedunia, Careers360, Quora, or news sites) for:
College: {req.college}
Branch: {req.branch or 'General'}
Year: {req.year or ''}

Search specifically using real university portal patterns:
1. Official timetable/schedule pages & PDFs on subdomains like timetable.<domain>, acad.<domain>, doaa.<domain>, or paths like /doaa/schedule, /academics/timetable, /class-schedule, /institute-time-table, /pdf_docs/schedule/class_time_table.pdf.
2. Official {req.branch or ''} department course structure / curriculum PDF (e.g. <dept>.<domain>, /pdf/, /course-structure).

Respond ONLY with raw valid JSON (no markdown fences):
{{
  "domain": "official university domain e.g. iiserb.ac.in (never wikipedia.org)",
  "timetable_urls": ["up to 3 official university URLs for the academic timetable/schedule"],
  "curriculum_urls": ["up to 3 official university URLs for the branch course structure/syllabus PDF or page"]
}}
"""
    data, sources = gemini_search_and_json(prompt, use_search=True)
    clean_sources = [s for s in sources if is_official_url(s["url"])]
    clean_tt = [u for u in (data.get("timetable_urls") or []) if is_official_url(u)]
    clean_cu = [u for u in (data.get("curriculum_urls") or []) if is_official_url(u)]
    all_urls = clean_tt + clean_cu + [s["url"] for s in clean_sources]
    domain_raw = (data.get("domain") or "").strip().lower()
    domain = domain_raw if domain_raw and not any(b in domain_raw for b in BLOCKED_DOMAINS) else infer_domain(all_urls)
    tt_sources = [{"title": "", "url": u, "snippet": ""} for u in clean_tt]
    cu_sources = [{"title": "", "url": u, "snippet": ""} for u in clean_cu]
    sources = clean_sources
    return {
        "college": req.college,
        "domain": domain,
        "timetable_sources": tt_sources or sources[:3],
        "curriculum_sources": cu_sources or sources[:3],
    }


@app.post("/api/fetch-courses")
async def fetch_courses(req: FetchCoursesRequest) -> Dict[str, Any]:
    corpus_parts: List[str] = []
    used_sources: List[str] = []
    for u in req.curriculum_urls[:3]:
        try:
            text, _ = await fetch_url_text(u, max_chars=18000)
            if len(text) > 120:
                corpus_parts.append(f"SOURCE: {u}\n{text}")
                used_sources.append(u)
        except Exception:
            continue

    extra_context = chr(10).join(corpus_parts)[:36000]
    site_hint = f"site:{req.domain} " if req.domain else ""
    prompt = f"""
Use Google Search ({site_hint}ONLY official college pages such as doaa, acad, registrar, or department PDFs — NEVER Wikipedia, Scribd, Shiksha, Collegedunia, Careers360, Quora, or blogs) and the provided curriculum text (if any) to find the real official courses for:
College: {req.college} ({req.domain})
Branch: {req.branch}
Year: {req.year} | Semester: {req.semester}

Respond ONLY with raw valid JSON (no markdown fences):
{{
  "courses": [
    {{
      "code": "string (official course code e.g. CHE 331)",
      "name": "string (official course title)",
      "dept": "string (short department code)",
      "credits": 4,
      "is_core": true
    }}
  ],
  "notes": "string"
}}
Only include real courses verified from search results or the fetched text.

FETCHED TEXT:
{extra_context}
"""
    data, sources = gemini_search_and_json(prompt, use_search=True)
    data["sources"] = used_sources or [s["url"] for s in sources if is_official_url(s["url"])]
    return data


@app.post("/api/lookup-course")
async def lookup_course(req: LookupCourseRequest) -> Dict[str, Any]:
    prompt = f"""
Use Google Search to find the official course code(s) for "{req.course_name}" at {req.college} ({req.domain}).
Respond ONLY with raw valid JSON (no markdown fences):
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
Never fabricate a course code if not found.
"""
    data, sources = gemini_search_and_json(prompt, use_search=True)
    data["search_hits"] = [s for s in sources if is_official_url(s["url"])]
    return data


@app.post("/api/fetch-timetable")
async def fetch_timetable(req: FetchTimetableRequest) -> Dict[str, Any]:
    corpus_parts: List[str] = []
    followed_pdfs: List[str] = []
    for u in req.timetable_urls[:3]:
        try:
            text, links = await fetch_url_text(u, max_chars=24000)
            if len(text) > 150:
                corpus_parts.append(f"SOURCE: {u}\n{text}")
            followed_pdfs.extend(links[:4])
        except Exception:
            continue

    for pdf_url in list(dict.fromkeys(followed_pdfs))[:2]:
        try:
            text, _ = await fetch_url_text(pdf_url, max_chars=26000)
            if len(text) > 200:
                corpus_parts.append(f"PDF SOURCE: {pdf_url}\n{text}")
        except Exception:
            continue

    course_list_str = "\n".join(
        f"- {c.code}: {c.name} ({c.credits} cr)" for c in req.courses
    )
    prompt = f"""
Use Google Search and the fetched timetable text below to find weekly class timings ONLY for these confirmed courses:
College: {req.college} ({req.domain}) | Semester: {req.semester}
Courses:
{course_list_str}

Respond ONLY with raw valid JSON (no markdown fences):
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
  "missing_courses": ["codes whose exact timings could not be verified"],
  "notes": "string"
}}
Rules:
- Handle BOTH timetable formats automatically:
  (a) Slot-system PDFs (common at IITs/IISERs): First read the weekly Slot Grid (e.g., Slot A = Mon 9-10, Tue 9-10, Thu 9-10), then look up which slot letter each course code belongs to and expand it into actual day/start/end timings + room, plus any separate lab/tutorial timings listed below the grid.
  (b) Direct table PDFs (common at NITs/IIITs): Read day/time/room/section rows directly for each course code.
- Use 24-hour decimal floats (9:30 AM = 9.5, 2:00 PM = 14.0).
- Valid days: Mon, Tue, Wed, Thu, Fri.
- Do NOT invent timings if a course is not in the source; put it in missing_courses.

FETCHED CONTENT:
{chr(10).join(corpus_parts)[:42000]}
"""
    extracted, sources = gemini_search_and_json(prompt, use_search=True)
    parsed_courses = extracted.get("parsed_courses") or []
    solutions = solve_timetables(parsed_courses, req.preferences, max_results=10)
    return {
        "college": req.college,
        "domain": req.domain,
        "source_release": extracted.get("source_release", "College Timetable"),
        "parsed_courses": parsed_courses,
        "missing_courses": extracted.get("missing_courses", []),
        "notes": extracted.get("notes", ""),
        "sources_checked": [
            u for u in (req.timetable_urls[:3] + followed_pdfs[:2] + [s["url"] for s in sources])
            if is_official_url(u)
        ],
        "solutions": solutions,
    }
    
