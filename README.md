# SlotCraft — Live College Timetable Curator (Full-Stack)

A real, zero-hardcoded-college web platform where **any** student enters their college name, branch, and year. The backend searches the live internet, downloads the college's official curriculum and master timetable PDFs/HTML pages, resolves extra course names to official course codes, and curates conflict-free weekly timetables tailored to the student's preferences.

## Quick Start (3 steps)

```bash
# 1. Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure your Gemini API key (used for structured PDF/HTML extraction)
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY

# 3. Run the server
uvicorn backend.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

## How It Works

1. **`POST /api/discover-college`** — Uses live web search to find the college's official domain, academic schedule/timetable page, and branch curriculum links.
2. **`POST /api/fetch-courses`** — Fetches the matched PDF/HTML pages, extracts text, and structures the exact core courses (`code`, `name`, `credits`, `dept`, `type`) for the student's branch and year.
3. **`POST /api/lookup-course`** — Searches `site:<college_domain> <course_name>` so a student can type any elective by name and fetch its official course code from their college's website.
4. **`POST /api/fetch-timetable`** — Downloads the college's latest released master timetable PDF/HTML, extracts lecture/lab/tutorial timings **only** for the student's confirmed course codes, and runs a backtracking constraint solver + preference scorer to return the top conflict-free weekly options.

## Notes

- Some university websites serve image-only scanned PDFs or require JavaScript rendering. For those portals, you can add Playwright (`pip install playwright && playwright install chromium`) as a fallback fetcher in `backend/main.py`.
- All exports (`.ics` Google/Apple Calendar, CSV, Print/PDF) work out of the box from the web UI.
