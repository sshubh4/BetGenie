import asyncio
import sys
import re
import html as html_module
from playwright.async_api import async_playwright
from collections import defaultdict
import pandas as pd
import numpy as np
import time
import os
import requests
from datetime import datetime
import random

# lxml optional; we don't depend on it for core functionality
try:
    from lxml import html as lxml_html
    _LXML_OK = True
except Exception:
    _LXML_OK = False


MLB_TEAMS = {
    "ARI": "ArizonaDiamondbacks",
    "ATL": "AtlantaBraves",
    "BAL": "BaltimoreOrioles",
    "BOS": "BostonRedSox",
    "CHC": "ChicagoCubs",
    "CIN": "CincinnatiReds",
    "CLE": "ClevelandGuardians",
    "COL": "ColoradoRockies",
    "CHW": "ChicagoWhiteSox",
    "DET": "DetroitTigers",
    "HOU": "HoustonAstros",
    "KCR": "KansasCityRoyals",
    "LAD": "LosAngelesDodgers",
    "MIA": "MiamiMarlins",
    "MIL": "MilwaukeeBrewers",
    "MIN": "MinnesotaTwins",
    "NYM": "NewYorkMets",
    "NYY": "NewYorkYankees",
    "ATH": "Athletics",
    "PIT": "PittsburghPirates",
    "SDP": "SanDiegoPadres",
    "SEA": "SeattleMariners",
    "SFG": "SanFranciscoGiants",
    "STL": "StLouisCardinals",
    "TBR": "TampaBayRays",
    "TEX": "TexasRangers",
    "TOR": "TorontoBlueJays",
    "WSN": "WashingtonNationals",
}


class PlaywrightMLBIncremental:
    # ===== Output shape controls =====
    MAX_BATTERS = 15
    MAX_PITCHERS = 9

    BASE_HEADERS = [
        'Gm#', 'Date', 'Boxscore', 'Boxscore URL', 'Tm', 'At', 'Opp', 'W/L', 'R', 'RA', 'Inn',
        'W-L', 'Rank', 'GB', 'Win', 'Loss', 'Save', 'Time', 'D/N', 'Attendance',
        'cLI', 'Streak', 'Orig. Scheduled', 'game_in_day', 'Season'
    ]

    OTHER_INFO_KEYS = [
        'time_of_game', 'attendance',
        'umpire_HP', 'umpire_1B', 'umpire_2B', 'umpire_3B', 'umpire_LF', 'umpire_RF'
    ]

    def __init__(
        self,
        teams: list[str] = None,
        since_season: int | None = None,
        page_pool_size: int = 6,                 # concurrent pages for boxscores
        batch_size: int = 70,                    # cooldown every N games
        cooldown_seconds: int = 90               # cooldown duration
    ):
        self.teams = teams or list(MLB_TEAMS.keys())
        self.since_season = since_season
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self._rate_lock = asyncio.Lock()
        self._next_ts = 0.0
        self.page_pool_size = page_pool_size
        self.page_pool = []
        self.batch_size = batch_size
        self.cooldown_seconds = cooldown_seconds

        # New: make stdout atomic and pace requests with jitter
        self.print_lock = asyncio.Lock()
        self.base_interval = 1.1  # ~1.15–1.55s incl. jitter

    # ---------- Athletics code helpers ----------
    def _canonical_code(self, team_abbr: str) -> str:
        """Unify Athletics to ATH for all outputs/rows/filenames."""
        return "ATH" if team_abbr in ("OAK", "ATH") else team_abbr

    def _schedule_code(self, team_abbr: str, season: int) -> str:
        """The code to use in Baseball-Reference SCHEDULE URLs."""
        if team_abbr in ("OAK", "ATH"):
            return "ATH" if season >= 2025 else "OAK"
        return team_abbr

    # -------- logging helpers --------
    async def _group_print(self, lines: list[str]):
        """Print a block of lines atomically to avoid interleaving across tasks."""
        async with self.print_lock:
            for ln in lines:
                print(ln, flush=True)

    # -------- polite pacing / jitter --------
    async def _wait_rate(self, min_interval: float | None = None):
        """Global rate limiter with jitter to avoid burst patterns."""
        interval = (min_interval if min_interval is not None else self.base_interval) + random.uniform(0.05, 0.45)
        async with self._rate_lock:
            now = time.monotonic()
            if now < self._next_ts:
                await asyncio.sleep(self._next_ts - now)
            self._next_ts = time.monotonic() + interval

    async def _safe_evaluate(self, page, expression: str, arg=None, retries: int = 1):
        last_err = None
        for attempt in range(retries + 1):
            try:
                if arg is None:
                    return await page.evaluate(expression)
                else:
                    return await page.evaluate(expression, arg)
            except Exception as e:
                last_err = e
                msg = str(e)
                if (
                    "Execution context was destroyed" in msg
                    or "most likely because of a navigation" in msg
                    or "Target closed" in msg
                    or "Navigating frame was detached" in msg
                ):
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=4000)
                    except Exception:
                        pass
                    await asyncio.sleep(0.1)
                    if attempt < retries:
                        continue
                break
        raise last_err

    async def setup(self):
        print("🚀 MLB Incremental Updater — Playwright FAST mode (JS off, blocked assets, concurrency)")
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-blink-features=AutomationControlled",
                "--disable-web-security",
                "--disable-features=VizDisplayCompositor",
            ],
        )
        # JS disabled: we parse static HTML
        self.context = await self.browser.new_context(
            java_script_enabled=False,
            user_agent=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"),
            viewport={"width": 1366, "height": 768},
            locale="en-US",
            timezone_id="America/New_York",
            accept_downloads=False,
        )

        # Block non-document requests (ads/analytics/etc.)
        async def hard_block(route, request):
            rtype = request.resource_type
            url = request.url
            if rtype != "document":
                await route.abort()
                return
            if any(host in url for host in (
                "googletagmanager.com", "google-analytics.com", "scoreboard",
                "chartbeat", "doubleclick", "adsystem", "adservice"
            )):
                await route.abort()
                return
            await route.continue_()
        await self.context.route("**/*", hard_block)

        # Slight stealth
        await self.context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });"
        )

        # Pool of pages for concurrent boxscores
        for _ in range(self.page_pool_size):
            self.page_pool.append(await self.context.new_page())

        # Dedicated page for schedules
        self.page = await self.context.new_page()

    async def cleanup(self):
        try:
            for p in self.page_pool:
                try:
                    await p.close()
                except Exception:
                    pass
            if self.page:
                try:
                    await self.page.close()
                except Exception:
                    pass
            if self.context:
                await self.context.close()
            if self.browser:
                await self.browser.close()
            if self.playwright:
                await self.playwright.stop()
        except Exception:
            pass
        print("✔ cleanup complete")

    def get_team_name(self, team_code: str, year: int | None = None):
        # Cleveland special-case handled for ID detection
        if team_code == "CLE":
            return ["ClevelandIndians", "ClevelandGuardians"]
        # Ensure ATH maps to the OaklandAthletics table id
        if team_code in ("OAK", "ATH"):
            return "OaklandAthletics"
        return MLB_TEAMS.get(team_code, team_code)

    # ---------- helpers to shape schedule into our base headers ----------
    def _detect_at_column(self, df: pd.DataFrame) -> str | None:
        """Try to find the '@' home/away indicator column and return its name."""
        candidates = []
        for c in df.columns:
            cname = str(c or "").strip()
            if cname == "" or cname.lower().startswith("unnamed"):
                candidates.append(c)
            elif cname in {"", "@", "Home"}:
                candidates.append(c)
        for c in candidates:
            vals = set(df[c].astype(str).str.strip().unique())
            if vals.issubset({"", "@"}) or "@" in vals:
                return c
        return None

    def _coerce_base_schedule(self, df: pd.DataFrame, season: int | None) -> pd.DataFrame:
        """Return a DataFrame with exactly BASE_HEADERS, filling missing with ''.
           If season is provided, set it; otherwise preserve existing 'Season'."""
        tmp = df.copy()

        # Ensure Boxscore URL column exists (we inserted it during schedule scrape)
        if "Boxscore URL" not in tmp.columns and "BoxscoreUrl" in tmp.columns:
            tmp["Boxscore URL"] = tmp["BoxscoreUrl"]

        # Ensure 'At' column
        if "At" not in tmp.columns:
            at_col = self._detect_at_column(tmp)
            tmp["At"] = tmp[at_col] if at_col else ""

        # game_in_day already computed during schedule scrape
        if "game_in_day" not in tmp.columns:
            tmp["game_in_day"] = 1

        # Season
        if season is not None:
            tmp["Season"] = season
        elif "Season" not in tmp.columns:
            tmp["Season"] = ""

        # Boxscore column name normalization
        if "Boxscore" not in tmp.columns and tmp.columns.size >= 3:
            # we renamed the 3rd column to "Boxscore" inside scrape_team_schedule()
            tmp["Boxscore"] = tmp.iloc[:, 2].astype(str)

        # Ensure all base headers exist
        for col in self.BASE_HEADERS:
            if col not in tmp.columns:
                tmp[col] = ""

        return tmp[self.BASE_HEADERS]

    async def scrape_team_schedule(self, site_team_abbr: str, season: int) -> pd.DataFrame:
        url = f"https://www.baseball-reference.com/teams/{site_team_abbr}/{season}-schedule-scores.shtml"
        try:
            await self._wait_rate()
            page = self.page
            print(f"  🌐 Loading schedule for {site_team_abbr} {season}")
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=25000)
            if resp and resp.status == 429:
                print("    ⚠ 429 on schedule; cooling 90s")
                await asyncio.sleep(90)
                await self._wait_rate()
                await page.goto(url, wait_until="domcontentloaded", timeout=25000)
            # Grab table directly from rendered HTML (no JS needed)
            result = await page.evaluate(
                """
                () => {
                  const table = document.getElementById('team_schedule');
                  if (!table) return { headers: [], rows: [] };
                  const headers = Array.from(table.querySelectorAll('thead th')).map(th => th.textContent.trim());
                  headers.splice(3, 0, 'Boxscore URL');
                  const rows = [];
                  const tbody = table.querySelector('tbody');
                  if (tbody) {
                    for (const row of tbody.querySelectorAll('tr')) {
                      const cells = row.querySelectorAll('th, td');
                      if (!cells || !cells.length) continue;
                      const rowData = [];
                      let boxscoreUrl = '';
                      for (const cell of cells) {
                        const link = cell.querySelector('a');
                        if (link && link.textContent.trim() == 'boxscore') {
                          const href = link.getAttribute('href') || '';
                          boxscoreUrl = href.startsWith('/') ? ('https://www.baseball-reference.com' + href) : href;
                          rowData.push('boxscore');
                        } else {
                          rowData.push(cell.textContent.trim());
                        }
                      }
                      if (boxscoreUrl) rowData.splice(3, 0, boxscoreUrl);
                      if (rowData.length >= 5) rows.push(rowData);
                    }
                  }
                  return { headers, rows };
                }
                """
            )
        except Exception as e:
            print(f"    ⚠ Failed to load schedule for {site_team_abbr} {season}: {e}")
            return pd.DataFrame()

        df = pd.DataFrame(result["rows"], columns=result["headers"]) if result and result.get('rows') else pd.DataFrame()
        print(f"    📅 Found {len(df)} games with boxscore links for {site_team_abbr} {season}")
        if df.empty:
            return df

        # Normalize columns and dates
        cols = list(df.columns)
        if len(cols) >= 3:
            cols[2] = "Boxscore"   # the 'boxscore' literal
        df.columns = cols
        df = df[df.iloc[:, 2].astype(str).eq("boxscore")]  # only rows that actually have boxscores

        # Hardcode Season right here so it's always clean
        df["Season"] = season

        date_raw = df["Date"].astype(str).str.replace(r"^\w+,\s*", "", regex=True)
        df["game_in_day"] = date_raw.str.extract(r"\((1|2)\)")[0].astype("Int64").fillna(1).astype(int)
        date_no_dh = date_raw.str.replace(r"\s*\((1|2)\)", "", regex=True).str.strip()
        df["Date_clean"] = np.where(
            date_no_dh.str.contains(r"\b\d{4}\b$"), date_no_dh, date_no_dh + f" {season}"
        )
        df["Date_parsed"] = pd.to_datetime(df["Date_clean"], errors="coerce")
        return df

    # ---------- Umpires regex fallback (works even if inside comments) ----------
    def _extract_umpires_from_html_regex(self, html_src: str) -> dict:
        """
        Find 'Umpires:' text anywhere in the raw HTML (including inside comments),
        then parse 'HP - Name, 1B - Name, ...' into fields.
        """
        out = {}
        if not html_src:
            return out

        # Try to capture the chunk right after 'Umpires:' up to the next tag close
        m = re.search(r'Umpires\s*:\s*(.*?)</', html_src, flags=re.I | re.S)
        if not m:
            return out

        block = m.group(1)
        block = re.sub(r'\s+', ' ', block).strip()

        keymap = {"HP": "umpire_HP", "1B": "umpire_1B", "2B": "umpire_2B",
                  "3B": "umpire_3B", "LF": "umpire_LF", "RF": "umpire_RF"}

        for part in re.split(r'[,;]+', block):
            part = part.strip()
            m2 = re.search(r'\b(HP|1B|2B|3B|LF|RF)\b\s*[-:]\s*([^,<>\.]+)', part, flags=re.I)
            if m2:
                pos = m2.group(1).upper()
                name = m2.group(2).strip()
                if re.match(r'^\(none\)$', name, flags=re.I):
                    name = ""
                out[keymap[pos]] = name
        return out

    async def scrape_boxscore(self, boxscore_url: str, team_name: str, page, logger=None):
        # Buffer logs for this game and print them atomically at the end
        lines = []
        async def logln(msg: str):
            lines.append(msg)

        if logger is None:
            logger = logln

        await self._wait_rate()
        t0 = time.time()
        await logger(f"      ↳ Loading boxscore: {boxscore_url}")
        resp = await page.goto(boxscore_url, wait_until="domcontentloaded", timeout=20000)

        # Exponential backoff on 429s
        backoff = self.cooldown_seconds
        tries = 0
        while resp and hasattr(resp, "status") and resp.status == 429 and tries < 4:
            await logger(f"        ⚠ 429 on boxscore — cooling down {backoff}s")
            await asyncio.sleep(backoff)
            await self._wait_rate()
            tries += 1
            backoff = min(int(backoff * 1.8), 300)
            resp = await page.goto(boxscore_url, wait_until="domcontentloaded", timeout=20000)

        # Detect Cleveland naming
        try:
            ids = await self._safe_evaluate(page, "() => Array.from(document.querySelectorAll('table[id]')).map(t=>t.id)")
        except Exception:
            ids = []
        actual_team_name = team_name
        if any("ClevelandGuardians" in tid for tid in ids):
            actual_team_name = "ClevelandGuardians"
        elif any("ClevelandIndians" in tid for tid in ids):
            actual_team_name = "ClevelandIndians"

        # Try DOM first for batting/pitching
        try:
            data = await self._safe_evaluate(
                page,
                """(teamName) => {
                    const data = { batter_headers: [], batter_stats: [], pitcher_headers: [], pitcher_stats: [], other_info: {} };
                    const battingTable = document.querySelector(`table[id*='${teamName}batting']`);
                    if (battingTable) {
                        const headers = Array.from(battingTable.querySelectorAll('thead th')).map(th => th.textContent.trim()).filter(Boolean);
                        data.batter_headers = headers.filter((h,i)=> i===0 || h !== headers[i-1]);
                        for (const row of battingTable.querySelectorAll('tbody tr')) {
                            if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                            const cells = row.querySelectorAll('td');
                            const nameCell = row.querySelector('th');
                            if (!nameCell || cells.length < (data.batter_headers.length - 1)) continue;
                            const arr = [nameCell.textContent.trim()];
                            if (arr[0].endsWith(' P')) {
                                const ab = cells[0]?.textContent.trim();
                                if (!ab || ab==='0' || ab==='0.0') continue;
                            }
                            for (let i=0; i<Math.min(cells.length, data.batter_headers.length-1); i++) arr.push(cells[i].textContent.trim());
                            data.batter_stats.push(arr);
                        }
                    }
                    const pitchingTable = document.querySelector(`table[id*='${teamName}pitching']`);
                    if (pitchingTable) {
                        const headers = Array.from(pitchingTable.querySelectorAll('thead th')).map(th => th.textContent.trim()).filter(Boolean);
                        data.pitcher_headers = headers.filter((h,i)=> i===0 || h !== headers[i-1]);
                        for (const row of pitchingTable.querySelectorAll('tbody tr')) {
                            if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                            const cells = row.querySelectorAll('td');
                            const nameCell = row.querySelector('th');
                            if (!nameCell || cells.length < (data.pitcher_headers.length - 1)) continue;
                            const arr = [nameCell.textContent.trim()];
                            for (let i=0; i<Math.min(cells.length, data.pitcher_headers.length-1); i++) arr.push(cells[i].textContent.trim());
                            data.pitcher_stats.push(arr);
                        }
                    }
                    return data;
                }""",
                actual_team_name,
            )
        except Exception:
            data = {"batter_headers": [], "batter_stats": [], "pitcher_headers": [], "pitcher_stats": [], "other_info": {}}

        # --- Try DOM for Umpires in visible sections (rare when JS off) ---
        try:
            info2 = await self._safe_evaluate(page, """
            () => {
              const out = {};
              const keymap = { HP: 'umpire_HP', '1B': 'umpire_1B', '2B': 'umpire_2B',
                               '3B': 'umpire_3B', LF: 'umpire_LF', RF: 'umpire_RF' };
              const blocks = Array.from(document.querySelectorAll("div.section_content"));
              const blk = blocks.find(b => {
                const s = b.querySelector("strong");
                return s && /\\bUmpires\\s*:/i.test(s.textContent || "");
              });
              if (!blk) return out;
              const text = blk.textContent.replace(/\\s+/g, " ").trim();
              const t = text.replace(/^Umpires\\s*:\\s*/i, "");
              for (const part of t.split(/[,;]+/)) {
                const m = part.trim().match(/^(HP|1B|2B|3B|LF|RF)\\s*[-:]\\s*(.+)$/i);
                if (m) {
                  const pos = m[1].toUpperCase();
                  let name = m[2].trim().replace(/[.]$/, "");
                  if (/^\\(none\\)$/i.test(name)) name = "";
                  out[keymap[pos]] = name;
                }
              }
              return out;
            }
            """)
        except Exception:
            info2 = {}

        if info2:
            data["other_info"] = { **(data.get("other_info") or {}), **info2 }

        # -------- COMMENT-NODE FALLBACK (DOM-injected parser for hidden tables + 'Umpires:') --------
        try:
            comment_data = await self._safe_evaluate(page, """
            (teamName) => {
              const out = { batter_headers: [], batter_stats: [], pitcher_headers: [], pitcher_stats: [], other_info: {} };

              const parseTable = (tbl, isBatting) => {
                const headers = Array.from(tbl.querySelectorAll('thead th'))
                  .map(th => th.textContent.trim()).filter(Boolean);
                const uniqHeaders = headers.filter((h,i)=> i===0 || h !== headers[i-1]);
                const rows = [];
                for (const tr of tbl.querySelectorAll('tbody tr')) {
                  const cls = tr.getAttribute('class') || '';
                  if (/(^|\\s)(sum|total)(\\s|$)/.test(cls)) continue;
                  const nameCell = tr.querySelector('th');
                  const cells = tr.querySelectorAll('td');
                  if (!nameCell || cells.length < (uniqHeaders.length - 1)) continue;
                  const arr = [nameCell.textContent.trim()];
                  if (isBatting && arr[0].endsWith(' P')) {
                    const ab = cells[0]?.textContent.trim();
                    if (!ab || ab === '0' || ab === '0.0') continue;
                  }
                  for (let i = 0; i < Math.min(cells.length, uniqHeaders.length - 1); i++) {
                    arr.push(cells[i].textContent.trim());
                  }
                  rows.push(arr);
                }
                return { headers: uniqHeaders, rows };
              };

              const keymap = { HP:'umpire_HP','1B':'umpire_1B','2B':'umpire_2B','3B':'umpire_3B',LF:'umpire_LF',RF:'umpire_RF' };

              const walker = document.createTreeWalker(document, NodeFilter.SHOW_COMMENT, null);
              let node;
              while ((node = walker.nextNode())) {
                const txt = node.data || '';
                if (!txt) continue;

                // If this comment likely contains a section with Umpires:
                if (/Umpires\\s*:/i.test(txt)) {
                  const div = document.createElement('div');
                  div.innerHTML = txt;
                  const sec = div.querySelector("div.section_content");
                  if (sec) {
                    const text = sec.textContent.replace(/\\s+/g, " ").trim().replace(/^Umpires\\s*:\\s*/i, "");
                    for (const part of text.split(/[,;]+/)) {
                      const m = part.trim().match(/^(HP|1B|2B|3B|LF|RF)\\s*[-:]\\s*(.+)$/i);
                      if (m) {
                        const pos = m[1].toUpperCase();
                        let name = m[2].trim().replace(/[.]$/, "");
                        if (/^\\(none\\)$/i.test(name)) name = "";
                        out.other_info[keymap[pos]] = name;
                      }
                    }
                  }
                }

                if (txt.indexOf('<table') === -1) continue;
                const container = document.createElement('div');
                container.innerHTML = txt;

                if (!out.batter_stats.length) {
                  const b = container.querySelector(`table[id*='${teamName}batting']`);
                  if (b) {
                    const r = parseTable(b, true);
                    if (r && r.rows && r.rows.length) {
                      out.batter_headers = r.headers;
                      out.batter_stats = r.rows;
                    }
                  }
                }
                if (!out.pitcher_stats.length) {
                  const p = container.querySelector(`table[id*='${teamName}pitching']`);
                  if (p) {
                    const r = parseTable(p, false);
                    if (r && r.rows && r.rows.length) {
                      out.pitcher_headers = r.headers;
                      out.pitcher_stats = r.rows;
                    }
                  }
                }
              }
              return out;
            }
            """, actual_team_name)

            if comment_data:
                if (not data.get("batter_stats")) and comment_data.get("batter_stats"):
                    data["batter_headers"] = comment_data.get("batter_headers", data.get("batter_headers", []))
                    data["batter_stats"] = comment_data.get("batter_stats", [])
                if (not data.get("pitcher_stats")) and comment_data.get("pitcher_stats"):
                    data["pitcher_headers"] = comment_data.get("pitcher_headers", data.get("pitcher_headers", []))
                    data["pitcher_stats"] = comment_data.get("pitcher_stats", [])
                if comment_data.get("other_info"):
                    data["other_info"] = { **(data.get("other_info") or {}), **comment_data["other_info"] }
        except Exception:
            # don't raise; we still have regex fallback below
            pass
        # ------------------ end comment-node fallback ------------------

        # --- Regex fallback for umpires from raw HTML (works even inside comments) ---
        try:
            html_src = await page.content()
        except Exception:
            html_src = ""
        if html_src:
            regex_umps = self._extract_umpires_from_html_regex(html_src)
            if regex_umps:
                data["other_info"] = { **(data.get("other_info") or {}), **regex_umps }

        elapsed = time.time() - t0
        bcnt = len(data.get('batter_stats', []))
        pcnt = len(data.get('pitcher_stats', []))

        # --- DEBUG: how many umpires + which positions we captured? ---
        oi = data.get("other_info") or {}
        ump_keys = ("umpire_HP","umpire_1B","umpire_2B","umpire_3B","umpire_LF","umpire_RF")
        ump_present = [(k.split('_',1)[1].upper(), oi.get(k, "")) for k in ump_keys if oi.get(k)]
        ump_count = len(ump_present)
        names_pretty = ", ".join([f"{pos}: {name or '—'}" for pos, name in ump_present]) or "none"

        await logger(f"      ✓ scraped {bcnt} batters, {pcnt} pitchers | {elapsed:.2f}s")
        await logger(f"      🧑‍⚖️ umpires found: {ump_count} [{names_pretty}]")
        await self._group_print(lines)  # atomic block print
        return data

    # ------------------ CSV writing with dynamic batter/pitcher grids ------------------
    async def append_boxscores_per_team(self, all_entries: list[list], final_headers: list[str], team_code: str):
        # team_code is canonical (e.g., ATH). Always write to canonical filename.
        team_path = os.path.join("teamgamelogs", f"{team_code}_boxscores.csv")
        os.makedirs("teamgamelogs", exist_ok=True)

        existing_df = pd.read_csv(team_path, low_memory=False) if os.path.exists(team_path) else pd.DataFrame()

        # Also merge any legacy OAK file into ATH (one-time normalization)
        if team_code == "ATH":
            legacy_path = os.path.join("teamgamelogs", "OAK_boxscores.csv")
            if os.path.exists(legacy_path):
                try:
                    legacy_df = pd.read_csv(legacy_path, low_memory=False)
                except Exception:
                    legacy_df = pd.DataFrame()
                if not legacy_df.empty:
                    # force Tm to ATH in legacy rows too
                    if 'Tm' in legacy_df.columns:
                        legacy_df['Tm'] = "ATH"
                    existing_df = pd.concat([legacy_df, existing_df], ignore_index=True)

        # Normalize Tm in any pre-existing data to the canonical team_code
        if not existing_df.empty and 'Tm' in existing_df.columns:
            existing_df['Tm'] = team_code

        existing_keys = set()
        if not existing_df.empty and {'Date', 'Boxscore URL'}.issubset(existing_df.columns):
            existing_keys = set(zip(existing_df['Date'].astype(str), existing_df['Boxscore URL'].astype(str)))

        sem = asyncio.Semaphore(self.page_pool_size)
        results = []

        async def worker(idx: int, entry: list):
            url = entry[3]
            key = (str(entry[1]), str(entry[3])) if len(entry) > 3 else None

            block = [f"   → [{team_code}] Game {idx}/{len(all_entries)} — {url}"]

            if key and key in existing_keys:
                block.append(f"      ⏩ Skipping existing game: {entry[1]} — {url}")
                await self._group_print(block)
                return None
            if not (url and isinstance(url, str) and url.startswith("http")):
                return None

            # team name choice (CLE special-case handled later in boxscore detection)
            lookup = self.get_team_name(team_code, entry[-1] if len(entry) > 0 else None)
            team_name = lookup[0] if isinstance(lookup, list) else lookup
            page = self.page_pool[idx % self.page_pool_size]

            async with sem:
                try:
                    await self._group_print(block[:1])  # header line; details printed inside scrape_boxscore
                    data = await self.scrape_boxscore(url, team_name, page=page)
                except Exception as e:
                    if 'Page crashed' in str(e) or 'Target crashed' in str(e):
                        try:
                            await page.close()
                        except Exception:
                            pass
                        new_page = await self.context.new_page()
                        self.page_pool[idx % self.page_pool_size] = new_page
                        data = await self.scrape_boxscore(url, team_name, page=new_page)
                    else:
                        await self._group_print(block + [f"      ❌ scrape error: {e}"])
                        return None

            results.append({
                "base": entry.copy(),  # already in BASE_HEADERS order
                "other": data.get("other_info", {}) or {},
                "batters": data.get("batter_stats", []) or [],
                "pitchers": data.get("pitcher_stats", []) or [],
                "batter_headers": data.get("batter_headers", []) or [],
                "pitcher_headers": data.get("pitcher_headers", []) or [],
            })
            return True

        # process in batches (with cooldown)
        total = len(all_entries)
        batch_start = 0
        while batch_start < total:
            batch_end = min(batch_start + self.batch_size, total)
            batch = all_entries[batch_start:batch_end]
            tasks = [asyncio.create_task(worker(batch_start + i + 1, entry)) for i, entry in enumerate(batch)]
            for coro in asyncio.as_completed(tasks):
                await coro
            batch_start = batch_end
            if batch_start < total:
                print(f"🛑 Cooldown: scraped {batch_start} games, sleeping {self.cooldown_seconds}s to avoid rate limit…", flush=True)
                await asyncio.sleep(self.cooldown_seconds)

        if not results:
            print("  • No new boxscores to append for this team.")
            return

        # Pick the longest header sets we saw (keep exact labels from BBRef)
        def pick_headers(items, key):
            best = []
            for r in items:
                hdrs = r.get(key, [])
                if len(hdrs) > len(best):
                    best = hdrs
            return best

        batter_headers_ref = pick_headers(results, "batter_headers")
        pitcher_headers_ref = pick_headers(results, "pitcher_headers")

        # Build final header list: base + other + fixed batter slots + fixed pitcher slots
        final_cols = list(self.BASE_HEADERS) + list(self.OTHER_INFO_KEYS)
        for i in range(1, self.MAX_BATTERS + 1):
            for h in batter_headers_ref:
                final_cols.append(f"batter_{i}_{h}")
        for i in range(1, self.MAX_PITCHERS + 1):
            for h in pitcher_headers_ref:
                final_cols.append(f"pitcher_{i}_{h}")

        # Flatten rows with padding
        flat_rows = []
        b_width = len(batter_headers_ref)
        p_width = len(pitcher_headers_ref)

        for r in results:
            base = r["base"]
            row = list(base)

            # other info
            row.extend([r["other"].get(k, "") for k in self.OTHER_INFO_KEYS])

            # batters
            bats = r["batters"]
            bats = [ (b + [""] * (b_width - len(b)))[:b_width] for b in bats ]
            if len(bats) < self.MAX_BATTERS:
                bats += [ [""] * b_width for _ in range(self.MAX_BATTERS - len(bats)) ]
            else:
                bats = bats[:self.MAX_BATTERS]
            for b in bats:
                row.extend(b)

            # pitchers
            pits = r["pitchers"]
            pits = [ (p + [""] * (p_width - len(p)))[:p_width] for p in pits ]
            if len(pits) < self.MAX_PITCHERS:
                pits += [ [""] * p_width for _ in range(self.MAX_PITCHERS - len(pits)) ]
            else:
                pits = pits[:self.MAX_PITCHERS]
            for p in pits:
                row.extend(p)

            flat_rows.append(row)

        df_new = pd.DataFrame(flat_rows, columns=final_cols)

        # Normalize Tm in new rows to the canonical team_code (e.g., ATH)
        if 'Tm' in df_new.columns:
            df_new['Tm'] = team_code

        # Append to existing, union columns if necessary
        if not existing_df.empty:
            # ensure all columns present in both frames
            for col in final_cols:
                if col not in existing_df.columns:
                    existing_df[col] = ""
            for col in existing_df.columns:
                if col not in df_new.columns:
                    df_new[col] = ""
            # keep a deterministic column order: base + other + batters + pitchers + (any legacy extras sorted)
            ordered = final_cols + [c for c in existing_df.columns if c not in final_cols]
            existing_df = existing_df.reindex(columns=ordered, fill_value="")
            df_new = df_new.reindex(columns=ordered, fill_value="")
            out_df = pd.concat([existing_df, df_new], ignore_index=True)
            # Drop duplicates by Date + Boxscore URL if both exist
            if {'Date','Boxscore URL'}.issubset(out_df.columns):
                out_df.drop_duplicates(subset=['Date','Boxscore URL'], keep='last', inplace=True)
        else:
            out_df = df_new

        # Final normalization: enforce Tm column to canonical code
        if 'Tm' in out_df.columns:
            out_df['Tm'] = team_code

        out_df.to_csv(team_path, index=False)
        print(f"  💾 Saved updated data for {team_code} → {team_path}")

    async def run(self):
        current_year = datetime.now().year
        for team_abbr in self.teams:
            team_t0 = time.time()

            canonical_code = self._canonical_code(team_abbr)  # e.g., ATH for Athletics
            print(f"\n== {canonical_code} incremental ==")

            # Always write Athletics data to ATH filename
            team_path = os.path.join("teamgamelogs", f"{canonical_code}_boxscores.csv")
            if os.path.exists(team_path):
                try:
                    existing_team_df = pd.read_csv(team_path, low_memory=False)
                except Exception:
                    existing_team_df = pd.DataFrame()
            else:
                existing_team_df = pd.DataFrame()

            # If there's an old OAK file, merge it into our view so we don't dupe
            if canonical_code == "ATH":
                legacy_path = os.path.join("teamgamelogs", "OAK_boxscores.csv")
                if os.path.exists(legacy_path):
                    try:
                        legacy_df = pd.read_csv(legacy_path, low_memory=False)
                    except Exception:
                        legacy_df = pd.DataFrame()
                    if not legacy_df.empty:
                        if 'Tm' in legacy_df.columns:
                            legacy_df['Tm'] = "ATH"
                        existing_team_df = pd.concat([legacy_df, existing_team_df], ignore_index=True)

            # Normalize existing Tm to canonical
            if not existing_team_df.empty and 'Tm' in existing_team_df.columns:
                existing_team_df['Tm'] = canonical_code

            latest_date = None
            min_season = self.since_season or (current_year - 2)
            if not existing_team_df.empty and 'Date' in existing_team_df.columns:
                tdate = existing_team_df['Date'].astype(str).str.replace(r"^\w+,\s*", "", regex=True)
                if 'Season' in existing_team_df.columns:
                    team_date_parsed = pd.to_datetime(tdate + ' ' + existing_team_df['Season'].astype(str), errors='coerce')
                else:
                    team_date_parsed = pd.to_datetime(tdate, errors='coerce')
                if team_date_parsed.notna().any():
                    latest_date = team_date_parsed.max()
                    if 'Season' in existing_team_df.columns:
                        try:
                            min_season = int(existing_team_df['Season'].max())
                        except Exception:
                            pass

            # schedules: single-threaded
            team_folder_exists = os.path.exists(os.path.join("teamgamelogs"))
            team_file_exists = os.path.exists(team_path)
            if not team_folder_exists or not team_file_exists:
                seasons_to_check = list(range(2021, current_year + 1))
            else:
                seasons_to_check = list(range(min_season, current_year + 1))

            per_season_dfs = []
            for season in seasons_to_check:
                site_code = self._schedule_code(team_abbr, season)  # OAK <2025, ATH >=2025
                df = await self.scrape_team_schedule(site_code, season)
                if df is None or df.empty:
                    print("    • no rows")
                    continue  # inside seasons loop
                # Hardcode/normalize columns
                df['Season'] = season
                df['Tm'] = canonical_code  # force team code to canonical in the rows
                per_season_dfs.append(df)

            if not per_season_dfs:
                print("  • nothing to append")
                print(f"✔ team {canonical_code} done | {(time.time()-team_t0):.2f}s", flush=True)
                continue  # inside teams loop

            combined = pd.concat(per_season_dfs, ignore_index=True)
            today = pd.Timestamp.today().normalize()
            if 'Date_parsed' in combined.columns:
                combined = combined[combined['Date_parsed'].notna() & (combined['Date_parsed'] <= today)]
            if latest_date is not None and 'Date_parsed' in combined.columns:
                mask_new = combined['Date_parsed'] > latest_date
                new_df = combined[mask_new].copy()
            else:
                new_df = combined.copy()

            if new_df.empty:
                print("  • up to date")
                print(f"✔ team {canonical_code} done | {(time.time()-team_t0):.2f}s", flush=True)
                continue  # inside teams loop

            # --- force base columns to match requested shape ---
            # Pass season=None so we preserve the per-row Season we set above
            base_df = self._coerce_base_schedule(new_df, season=None)
            # Redundant safety: ensure Tm is canonical right before entries
            base_df['Tm'] = canonical_code

            final_headers = self.BASE_HEADERS
            entries = base_df.values.tolist()

            print(f"  ▶ new games: {len(entries)}")
            append_t0 = time.time()
            await self.append_boxscores_per_team(entries, final_headers, canonical_code)
            print(f"  ✔ appended {len(entries)} games | {(time.time()-append_t0):.2f}s", flush=True)
            print(f"✔ team {canonical_code} done | {(time.time()-team_t0):.2f}s", flush=True)


async def main():
    start_all = time.time()
    updater = PlaywrightMLBIncremental()  # defaults: pool=6, batch=70, cooldown=90
    try:
        t0 = time.time()
        await updater.setup()
        print(f"✔ setup complete | {(time.time()-t0):.2f}s")
        t1 = time.time()
        await updater.run()
        print(f"✔ run complete | {(time.time()-t1):.2f}s")
    finally:
        t2 = time.time()
        await updater.cleanup()
        print(f"🏁 total elapsed | {(time.time()-start_all):.2f}s")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    asyncio.run(main())
