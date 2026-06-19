#!/usr/bin/env python3
"""
AI Infrastructure Alpha Briefing
Runs daily via GitHub Actions. Generates a comprehensive AI infrastructure
briefing using Claude Opus 4.8 + Exa web search, exports to PDF, uploads
to Google Drive, and pushes a notification via ntfy.
"""

import json
import logging
import os
import sys
from datetime import datetime, timezone

import anthropic
import requests
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaInMemoryUpload
from playwright.sync_api import sync_playwright

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY       = os.environ["ANTHROPIC_API_KEY"]
EXA_API_KEY             = os.environ["EXA_API_KEY"]
GOOGLE_SA_JSON          = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]
GOOGLE_DRIVE_FOLDER_ID  = os.environ.get("GOOGLE_DRIVE_FOLDER_ID", "")
NTFY_TOPIC              = os.environ.get("NTFY_TOPIC", "AI-infra-briefing")

MODEL          = "claude-opus-4-8"
MAX_TOKENS     = 16000
MAX_TOOL_ROUNDS = 25   # safety cap on search iterations

# ---------------------------------------------------------------------------
# Exa search (called as Claude tool)
# ---------------------------------------------------------------------------
def exa_search(query: str, num_results: int = 10, start_published_date: str = None) -> dict:
    payload = {
        "query": query,
        "numResults": min(num_results, 25),
        "type": "auto",
        "contents": {
            "text": {"maxCharacters": 3000},
            "highlights": {"numSentences": 4, "highlightsPerUrl": 2},
        },
    }
    if start_published_date:
        payload["startPublishedDate"] = start_published_date

    resp = requests.post(
        "https://api.exa.ai/search",
        headers={"x-api-key": EXA_API_KEY, "Content-Type": "application/json"},
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


TOOLS = [
    {
        "name": "web_search",
        "description": (
            "Search the web for current news, stock prices, financial data, company "
            "filings, earnings, and market analysis. Call this repeatedly with targeted "
            "queries to gather comprehensive, cited data across all supply-chain layers. "
            "Example queries: 'NVDA stock price today June 2025', "
            "'AI chip supply chain news last 24 hours', 'TSMC earnings Q2 2025 guidance'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 10, max 25)",
                    "default": 10,
                },
                "start_published_date": {
                    "type": "string",
                    "description": (
                        "Only return results published after this ISO timestamp, "
                        "e.g. '2025-06-18T00:00:00' to restrict to last 24 hours."
                    ),
                },
            },
            "required": ["query"],
        },
    }
]


def handle_tool(name: str, inputs: dict) -> str:
    if name == "web_search":
        log.info(f"  [search] {inputs['query']!r}")
        result = exa_search(**inputs)
        log.info(f"           → {len(result.get('results', []))} results")
        return json.dumps(result)
    raise ValueError(f"Unknown tool: {name}")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
PROMPT = """
Today is {today}. You are producing the daily AI Infrastructure Alpha Briefing.

Scan news and social media across AI, energy, and compute supply chains. Surface alpha insights — second-order thinking that explains *why* moves matter, not just what happened.

GENERAL RULES
- CITE EVERYTHING. Every figure, claim, rating, development, and price gets a source (publication + linkable URL). Prefer primary sources (filings/IR, Reuters, Bloomberg, exchange data). No uncited numbers.
- Whenever you REFERENCE A COMPANY anywhere, include its stock context: latest price, the session's move in $ and %, and direction. Mark figures approximate/intraday and timestamp them.
- COVER THE WHOLE SUPPLY CHAIN — not just mega-caps. Span:
  • GPUs/accelerators: NVDA, AMD
  • Custom silicon/ASIC: AVGO, MRVL, custom hyperscaler chips
  • CPUs: INTC, ARM
  • Foundry: TSM
  • Semicap/equipment: ASML, AMAT, LRCX, KLAC, TER, ACLS
  • Memory/HBM: MU, SK Hynix, Samsung
  • Advanced packaging & substrates
  • Networking/interconnect: ANET, CRDO, ALAB, Cisco
  • Optics: COHR, LITE, FN
  • EDA: CDNS, SNPS
  • Hyperscalers/cloud: MSFT, GOOGL, AMZN, META, ORCL
  • AI-native/software: PLTR
  • Power & nuclear: CEG, VST, TLN, NRG, OKLO, SMR
  • Grid/electrical: GEV, ETN, POWL
  • Data-center/REIT/cooling: VRT, EQIX, DLR, SMCI, DELL
  • Critical materials/rare earths: MP
- ADDRESS KEY PRIVATE PLAYERS explicitly: SpaceX/Starlink/Starshield, OpenAI, Anthropic, xAI, Databricks, CoreWeave, etc. Explain their role, why they matter to public names, flag NOT directly investable, and name public proxies.
- This is information to support the reader's own decisions. NOT investment advice.

RESEARCH — use web_search extensively and repeatedly before writing:
1. Search the last 24h news for each supply-chain layer above.
2. Search current stock prices and session moves for every key ticker.
3. Search recent earnings, guidance, analyst upgrades/downgrades.
4. Search funding rounds, partnerships, M&A, regulatory developments.
5. Search upcoming earnings dates, FOMC meetings, product launches, policy events.
6. Identify 5–10 material developments; for each: surface narrative + under-the-surface insight.
7. Rank developments by 6–12 month impact on incentives, margins, or competitive moats.
8. Identify 2–3 second-order trades or positioning ideas.

OUTPUT FORMAT — output ONE complete HTML document and NOTHING ELSE. Start with <!DOCTYPE html> and end with </html>. No markdown, no code fences, no explanatory text outside the HTML. Embed all CSS and JavaScript inline. Light mode, clean card layout, mobile-friendly, readable on a phone.

Structure the HTML top to bottom:

A. EXEC SUMMARY — bold one-line thesis, then two columns: "First-order — what happened" / "Second-order — what it means". Cited. Key points bold.

B. AI INFRA INDEX — 0–100 composite gauge rendered as an SVG/CSS gauge, plus horizontal driver bars for: Demand Momentum, Supply Tightness, Power/Grid Headroom, Financing Quality, Valuation, Policy Risk.

C. DEVELOPMENTS TABLE — sortable via vanilla JS: Rank | Name | Development | Surface Narrative | Under-the-Surface Insight | Impact (H/M/L badge). Default sort by Impact.

D. SECOND-ORDER TRADES — 2–3 card-style positioning ideas with thesis, entry logic, risk, and time horizon.

E. COMPANY-BY-COMPANY NOTES — for each key company, a prose block:
   • Heading: "TICKER — COMPANY NAME — stance" (e.g. "NVDA — Nvidia — Buy / core compounder")
   • Paragraph of CITED figures (revenue, YoY growth, segment breakdown, latest price, session move, P/E TTM)
   • Surface: [one line]
   • Under the surface: [one line]
   • Risk: or Call: [one line]
   Group by supply-chain layer. Include a KEY PRIVATE PLAYERS subsection (SpaceX, OpenAI, xAI, Anthropic, CoreWeave, Databricks) with: role, why it matters to public names, NOT investable flag, public proxies.

F. BUY / HOLD / SELL BOARD — three parallel columns. Each entry: ticker, company, price, session move %, 1st-order reason (1 line), 2nd-order reason (1 line).

G. FORWARD CATALYST CALENDAR — sortable table: Date | Event | Type (Fed/Earnings/Lockup/Policy/Product/Other) | Names affected | Second-order read. Cover next 4–6 weeks plus any known major dated events.

H. VALUATION SNAPSHOT — sortable table of ~50 AI-infra names: Ticker | Company | Price | Day $ | Day % | P/E TTM | Why it moved (Company/Sector/Macro-Politics tag) | Layer. Color-code day-move cells green (up) / red (down). Mark missing values —. Cite price source. Group rows by supply-chain layer with visual separators.

I. FOOTER — next 3 dated catalysts, full numbered source list with links, and disclaimer: "Not investment advice. All figures are approximate and intraday as of {today}. Past performance is not indicative of future results."

Sort all tables using vanilla JS (click column headers to sort). Use a consistent color palette and card layout throughout. Make it polished and readable on both desktop and mobile.
""".strip()


# ---------------------------------------------------------------------------
# Briefing generation (Claude + tool-use loop)
# ---------------------------------------------------------------------------
def generate_briefing(today: str) -> str:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    prompt = PROMPT.format(today=today)
    messages = [{"role": "user", "content": prompt}]

    for round_num in range(MAX_TOOL_ROUNDS):
        log.info(f"Claude round {round_num + 1}/{MAX_TOOL_ROUNDS}")
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            tools=TOOLS,
            messages=messages,
        )
        log.info(f"  stop_reason={response.stop_reason}  blocks={len(response.content)}")

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    text = block.text.strip()
                    # Strip accidental markdown fences
                    if text.startswith("```"):
                        text = text.split("\n", 1)[-1]
                        text = text.rsplit("```", 1)[0].strip()
                    if "<!doctype html" in text.lower() or "<html" in text.lower():
                        return text
            raise RuntimeError("Claude returned end_turn but no HTML found in response.")

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    try:
                        content = handle_tool(block.name, block.input)
                    except Exception as exc:
                        log.warning(f"Tool error: {exc}")
                        content = json.dumps({"error": str(exc)})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                    })
            messages.append({"role": "user", "content": tool_results})
        else:
            raise RuntimeError(f"Unexpected stop_reason: {response.stop_reason}")

    raise RuntimeError(f"Exceeded {MAX_TOOL_ROUNDS} tool rounds without producing HTML.")


# ---------------------------------------------------------------------------
# HTML → PDF via Playwright headless Chromium
# ---------------------------------------------------------------------------
def html_to_pdf(html: str) -> bytes:
    log.info("Rendering HTML → PDF via headless Chromium...")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_content(html, wait_until="networkidle")
        pdf_bytes = page.pdf(
            format="A4",
            print_background=True,
            margin={"top": "1.5cm", "right": "1.5cm", "bottom": "1.5cm", "left": "1.5cm"},
        )
        browser.close()
    log.info(f"PDF size: {len(pdf_bytes):,} bytes")
    return pdf_bytes


# ---------------------------------------------------------------------------
# Upload to Google Drive (service account)
# ---------------------------------------------------------------------------
def upload_to_drive(pdf_bytes: bytes, filename: str) -> str:
    log.info(f"Uploading to Google Drive: {filename!r}")
    creds = service_account.Credentials.from_service_account_info(
        json.loads(GOOGLE_SA_JSON),
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    svc = build("drive", "v3", credentials=creds, cache_discovery=False)

    meta = {"name": filename, "mimeType": "application/pdf"}
    if GOOGLE_DRIVE_FOLDER_ID:
        meta["parents"] = [GOOGLE_DRIVE_FOLDER_ID]

    uploaded = svc.files().create(
        body=meta,
        media_body=MediaInMemoryUpload(pdf_bytes, mimetype="application/pdf"),
        fields="id,webViewLink",
    ).execute()

    svc.permissions().create(
        fileId=uploaded["id"],
        body={"type": "anyone", "role": "reader"},
    ).execute()

    link = uploaded["webViewLink"]
    log.info(f"Drive link: {link}")
    return link


# ---------------------------------------------------------------------------
# ntfy push notification
# ---------------------------------------------------------------------------
def send_notification(drive_url: str, today: str) -> None:
    log.info(f"Sending ntfy push to topic={NTFY_TOPIC!r}")
    requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        headers={
            "Title": "AI Infra Briefing Ready",
            "Priority": "high",
            "Tags": "chart_with_upwards_trend,money_with_wings",
            "Click": drive_url,
        },
        data=f"Your AI Infra Alpha Briefing for {today} is ready. Tap to open.",
        timeout=15,
    )
    log.info("Notification sent.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    filename = f"AI Infra Alpha Briefing — {today}.pdf"

    log.info(f"=== AI Infra Alpha Briefing | {today} ===")

    log.info("Step 1/4  Generating briefing (Claude + Exa)...")
    html = generate_briefing(today)
    log.info(f"          HTML length: {len(html):,} chars")

    # Save HTML as backup artifact
    html_path = f"/tmp/briefing-{datetime.now(timezone.utc).strftime('%Y%m%d')}.html"
    with open(html_path, "w") as f:
        f.write(html)
    log.info(f"          HTML backup: {html_path}")

    log.info("Step 2/4  Converting HTML → PDF...")
    pdf = html_to_pdf(html)

    log.info("Step 3/4  Uploading PDF to Google Drive...")
    drive_url = upload_to_drive(pdf, filename)

    log.info("Step 4/4  Sending push notification...")
    send_notification(drive_url, today)

    log.info(f"=== Done. Briefing: {drive_url} ===")
    print(f"\n✓ Briefing: {drive_url}")


if __name__ == "__main__":
    main()
