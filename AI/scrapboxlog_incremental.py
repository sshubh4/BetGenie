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
try:
    from lxml import html as lxml_html
    _LXML_OK = True
except Exception:
    _LXML_OK = False


MLB_TEAMS = {
    "NYM": "NewYorkMets",
    "NYY": "NewYorkYankees",
    "OAK": "OaklandAthletics",
    "PHI": "PhiladelphiaPhillies",
    "LAA": "LosAngelesAngels",
}


class PlaywrightMLBIncremental:
    def __init__(self, teams: list[str] = None, since_season: int | None = None):
        self.teams = teams or list(MLB_TEAMS.keys())
        self.since_season = since_season  # optional lower bound
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self._rate_lock = asyncio.Lock()
        self._next_ts = 0.0

    async def _wait_rate(self, min_interval: float = 2.4):
        async with self._rate_lock:
            now = time.monotonic()
            if now < self._next_ts:
                await asyncio.sleep(self._next_ts - now)
            self._next_ts = time.monotonic() + min_interval

    async def _safe_evaluate(self, page, expression: str, arg=None, retries: int = 2):
        """Evaluate JS on a page with retries if the execution context was destroyed by navigation."""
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
                    # give the page a moment to settle
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        pass
                    try:
                        await page.wait_for_load_state("networkidle", timeout=5000)
                    except Exception:
                        pass
                    await asyncio.sleep(0.3)
                    if attempt < retries:
                        continue
                break
        raise last_err

    async def setup(self):
        print("🚀 MLB Incremental Updater - append only (by date)")
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(
            headless=False,
            args=[
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-blink-features=AutomationControlled",
                "--disable-web-security",
                "--disable-features=VizDisplayCompositor",
            ],
        )
        self.context = await self.browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
            timezone_id="America/New_York",
        )
        self.page = await self.context.new_page()
        await self.page.add_init_script(
            """
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
            window.chrome = { runtime: {} };
            Object.defineProperty(navigator, 'plugins', { get: () => [1,2,3,4] });
            """
        )
        # Avoid routing to reduce chance of driver EPIPE issues

    async def cleanup(self):
        # Close all pages first to avoid event-listener races
        try:
            if self.context:
                for p in list(self.context.pages):
                    try:
                        await p.close()
                    except Exception:
                        pass
                # Give a brief moment for detach events to settle
                await asyncio.sleep(0.1)
                try:
                    await self.context.close()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            if self.browser:
                await self.browser.close()
        except Exception:
            pass
        try:
            if self.playwright:
                await self.playwright.stop()
        except Exception:
            pass

    def get_team_name(self, team_code: str, year: int | None = None):
        if team_code == "CLE":
            return ["ClevelandIndians", "ClevelandGuardians"]
        return MLB_TEAMS.get(team_code, team_code)

    async def scrape_team_schedule(self, team_abbr: str, season: int) -> pd.DataFrame:
        url = f"https://www.baseball-reference.com/teams/{team_abbr}/{season}-schedule-scores.shtml"
        try:
            await self._wait_rate()
            resp = await self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
            if resp and resp.status == 429:
                await asyncio.sleep(300)
                await self._wait_rate()
                await self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
            await asyncio.sleep(0.3)
            await self.page.wait_for_selector("#team_schedule", timeout=5000)
            result = await self.page.evaluate(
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
                      const rowData = [];
                      let boxscoreUrl = '';
                      for (const cell of cells) {
                        const link = cell.querySelector('a');
                        if (link && link.textContent.trim() === 'boxscore') {
                          boxscoreUrl = link.href;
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
        except Exception:
            if not _LXML_OK:
                return pd.DataFrame()
            try:
                resp = requests.get(url, headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
                    "Referer": "https://www.baseball-reference.com/",
                }, timeout=30)
                if resp.status_code != 200:
                    return pd.DataFrame()
                root = lxml_html.fromstring(resp.content)
                table = root.get_element_by_id('team_schedule')
                headers = []
                rows = []
                if table is not None:
                    thead = table.xpath('.//thead')
                    if thead:
                        headers = [h.text_content().strip() for h in thead[0].xpath('.//th')]
                        if headers:
                            headers.insert(3, 'Boxscore URL')
                    tbody = table.xpath('.//tbody')
                    if tbody:
                        for tr in tbody[0].xpath('./tr'):
                            cells = tr.xpath('./th|./td')
                            if not cells:
                                continue
                            row = []
                            box_url = ''
                            for cell in cells:
                                a = cell.xpath('.//a')
                                if a and (a[0].text_content() or '').strip() == 'boxscore':
                                    href = a[0].get('href') or ''
                                    box_url = f"https://www.baseball-reference.com{href}" if href.startswith('/') else href
                                    row.append('boxscore')
                                else:
                                    row.append((cell.text_content() or '').strip())
                            if box_url:
                                row.insert(3, box_url)
                            if len(row) >= 5:
                                rows.append(row)
                result = { 'headers': headers, 'rows': rows }
            except Exception:
                return pd.DataFrame()

        df = pd.DataFrame(result["rows"], columns=result["headers"]) if result and result.get('rows') else pd.DataFrame()
        if df.empty:
            return df
        cols = list(df.columns)
        cols[2] = "Boxscore"
        df.columns = cols
        df = df[df.iloc[:, 2].astype(str).eq("boxscore")]
        date_raw = df["Date"].astype(str).str.replace(r"^\w+,\s*", "", regex=True)
        df["game_in_day"] = date_raw.str.extract(r"\((1|2)\)")[0].astype("Int64").fillna(1).astype(int)
        date_no_dh = date_raw.str.replace(r"\s*\((1|2)\)", "", regex=True).str.strip()
        # Ensure year present by appending season when missing
        df["Date_clean"] = np.where(
            date_no_dh.str.contains(r"\b\d{4}\b$"), date_no_dh, date_no_dh + f" {season}"
        )
        df["Date_parsed"] = pd.to_datetime(df["Date_clean"], errors="coerce")
        return df

    async def scrape_boxscore(self, boxscore_url: str, team_name: str, page=None):
        p = page or self.page
        await self._wait_rate()
        try:
            await p.goto(boxscore_url, wait_until="domcontentloaded", timeout=60000)
        except Exception as nav_err:
            # Retry once for transient aborts
            if 'ERR_ABORTED' in str(nav_err):
                await asyncio.sleep(0.8)
                await self._wait_rate()
                await p.goto(boxscore_url, wait_until="domcontentloaded", timeout=60000)
            else:
                raise
        try:
            await p.wait_for_load_state("networkidle", timeout=10000)
        except Exception:
            pass
        await asyncio.sleep(0.3)
        # Cleveland handling
        actual_team_name = team_name
        if team_name in ["ClevelandIndians", "ClevelandGuardians"]:
            table_ids = await self._safe_evaluate(p, """() => Array.from(document.querySelectorAll('table[id]')).map(t=>t.id)""")
            if any("ClevelandGuardians" in tid for tid in table_ids):
                actual_team_name = "ClevelandGuardians"
            elif any("ClevelandIndians" in tid for tid in table_ids):
                actual_team_name = "ClevelandIndians"
        # Wait briefly for batting table
        try:
            await p.wait_for_selector(f"table[id*='{actual_team_name}batting']", timeout=3000)
        except Exception:
            pass
        await asyncio.sleep(0.2)
        boxscore_data = await self._safe_evaluate(
            p,
            f"""
            (teamName) => {{
                const data = {{ batter_headers: [], batter_stats: [], pitcher_headers: [], pitcher_stats: [], other_info: {{}} }};
                const battingTable = document.querySelector(`table[id*='${{teamName}}batting']`);
                if (battingTable) {{
                    const headers = Array.from(battingTable.querySelectorAll('thead th')).map(th => th.textContent.trim()).filter(Boolean);
                    data.batter_headers = headers.filter((h,i)=> i===0 || h !== headers[i-1]);
                    for (const row of battingTable.querySelectorAll('tbody tr')) {{
                        if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                        const cells = row.querySelectorAll('td');
                        const nameCell = row.querySelector('th');
                        if (!nameCell || cells.length < (data.batter_headers.length - 1)) continue;
                        const arr = [nameCell.textContent.trim()];
                        if (arr[0].endsWith(' P')) {{
                            const ab = cells[0]?.textContent.trim();
                            if (!ab || ab==='0' || ab==='0.0') continue;
                        }}
                        for (let i=0; i<Math.min(cells.length, data.batter_headers.length-1); i++) arr.push(cells[i].textContent.trim());
                        data.batter_stats.push(arr);
                    }}
                }}
                const pitchingTable = document.querySelector(`table[id*='${{teamName}}pitching']`);
                if (pitchingTable) {{
                    const headers = Array.from(pitchingTable.querySelectorAll('thead th')).map(th => th.textContent.trim()).filter(Boolean);
                    data.pitcher_headers = headers.filter((h,i)=> i===0 || h !== headers[i-1]);
                    for (const row of pitchingTable.querySelectorAll('tbody tr')) {{
                        if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                        const cells = row.querySelectorAll('td');
                        const nameCell = row.querySelector('th');
                        if (!nameCell || cells.length < (data.pitcher_headers.length - 1)) continue;
                        const arr = [nameCell.textContent.trim()];
                        for (let i=0; i<Math.min(cells.length, data.pitcher_headers.length-1); i++) arr.push(cells[i].textContent.trim());
                        data.pitcher_stats.push(arr);
                    }}
                }}
                return data;
            }}
            """,
            actual_team_name,
        )
        # Extract meta (time_of_game, attendance) first, then umpires using robust parsing
        try:
            try:
                await p.wait_for_selector('#div_2274752862', timeout=2000)
            except Exception:
                pass
            meta = await self._safe_evaluate(
                p,
                """
                () => {
                    const out = { time_of_game: '', attendance: '' };
                    function textOf(el) { return (el ? (el.innerText || el.textContent || '') : '').trim(); }
                    function parseLines(s) {
                        return (s || '').split(/\n|<br\s*\/?>(?i)/i).map(x => x.replace(/<[^>]*>/g,' ').trim()).filter(Boolean);
                    }
                    const gi = document.querySelector('#div_2274752862');
                    const metaEl = document.querySelector('#meta');
                    const blocks = [];
                    if (gi) blocks.push(textOf(gi));
                    if (metaEl) blocks.push(textOf(metaEl));
                    const all = document.querySelector('#all_game_info');
                    if (all) {
                        for (const node of all.childNodes) {
                            if (node.nodeType === Node.COMMENT_NODE && node.data) {
                                blocks.push(node.data);
                            }
                        }
                    }
                    // Scan all blocks for Time/Attendance
                    for (const b of blocks) {
                        const lines = parseLines(b);
                        for (const line of lines) {
                            const l = line.trim();
                            if (!out.time_of_game) {
                                const m = l.match(/^(?:Time of Game|Game Duration)\s*:\s*(.+)$/i);
                                if (m) out.time_of_game = m[1].trim();
                            }
                            if (!out.attendance) {
                                const a = l.match(/^Attendance\s*:\s*([0-9,]+).*$/i);
                                if (a) out.attendance = a[1].trim();
                            }
                        }
                    }
                    if (!out.attendance) {
                        const t = textOf(document.body);
                        const a = t.match(/Attendance\s*:\s*([0-9,]+)/i);
                        if (a) out.attendance = a[1].trim();
                    }
                    if (!out.time_of_game) {
                        const t = textOf(document.body);
                        const m = t.match(/(?:Time of Game|Game Duration)\s*:\s*([0-9]{1,2}:[0-9]{2})/i);
                        if (m) out.time_of_game = m[1].trim();
                    }
                    return out;
                }
                """
            )
            boxscore_data['other_info'] = boxscore_data.get('other_info', {})
            boxscore_data['other_info']['time_of_game'] = meta.get('time_of_game','') if isinstance(meta, dict) else ''
            boxscore_data['other_info']['attendance'] = meta.get('attendance','') if isinstance(meta, dict) else ''
        except Exception:
            boxscore_data['other_info'] = boxscore_data.get('other_info', {})
            boxscore_data['other_info'].setdefault('time_of_game','')       
            boxscore_data['other_info'].setdefault('attendance','')

        # Extract umpires from visible DOM, comment-wrapped sections, and body text
        try:
            meta_ump = await self._safe_evaluate(p, """
            () => {
                const out = {
                umpire_HP: '', umpire_1B: '', umpire_2B: '',
                umpire_3B: '', umpire_LF: '', umpire_RF: ''
                };

                const root = document.querySelector('#div_2274752862') || document;
                if (!root) return out;

                function clean(s) {
                    return (s || '').replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();
                }

                // Look for a line starting with "Umpires:" then parse each position
                const text = clean(root.innerText || root.textContent || '');
                const umpMatch = text.match(/Umpires\s*:\s*(.*)/i);
                if (umpMatch) {
                const after = umpMatch[1];
                const re = /(HP|1B|2B|3B|LF|RF)\s*[:\\-–—]\\s*([^,;.]+?)(?=(?:,|;|\\.|$))/gi;
                let m;
                while ((m = re.exec(after))) {
                    const pos = m[1].toUpperCase();
                    const name = m[2].trim();
                    if (pos === 'HP') out.umpire_HP = name;
                    if (pos === '1B') out.umpire_1B = name;
                    if (pos === '2B') out.umpire_2B = name;
                    if (pos === '3B') out.umpire_3B = name;
                    if (pos === 'LF') out.umpire_LF = name;
                    if (pos === 'RF') out.umpire_RF = name;
                }
            }

            return out;
            }   
                                       
            """)

            for k, v in (meta_ump or {}).items():
                boxscore_data['other_info'][k] = v or boxscore_data['other_info'].get(k, '')
        except Exception:
            pass

        # Final HTML regex fallback for umpires if still empty
        try:
            need_keys = ['umpire_HP','umpire_1B','umpire_2B','umpire_3B','umpire_LF','umpire_RF']
            if not any(boxscore_data['other_info'].get(k) for k in need_keys):
                html_src = await p.content()
                html_text = html_module.unescape(html_src)
                # Try to capture the Umpires line
                m = re.search(r"Umpires:\s*(?:<[^>]+>\s*)*([^<\n]+)", html_text, flags=re.IGNORECASE | re.DOTALL)
                if m:
                    line = m.group(1)
                    for pos, name in re.findall(r"(HP|1B|2B|3B|LF|RF)\s*[:\-\u2013\u2014]\s*([^,;\.<>\n]+)", line, flags=re.IGNORECASE):
                        key_map = {'HP':'umpire_HP','1B':'umpire_1B','2B':'umpire_2B','3B':'umpire_3B','LF':'umpire_LF','RF':'umpire_RF'}
                        boxscore_data['other_info'][key_map[pos.upper()]] = name.strip().strip('()')
                # If still empty, scan whole HTML for tokens
                if not any(boxscore_data['other_info'].get(k) for k in need_keys):
                    for pos, name in re.findall(r"(HP|1B|2B|3B|LF|RF)\s*[:\-\u2013\u2014]\s*([^,;\.<>\n]+)", html_text, flags=re.IGNORECASE):
                        key_map = {'HP':'umpire_HP','1B':'umpire_1B','2B':'umpire_2B','3B':'umpire_3B','LF':'umpire_LF','RF':'umpire_RF'}
                        boxscore_data['other_info'][key_map[pos.upper()]] = name.strip().strip('()')
        except Exception:
            pass
        return boxscore_data

    def _align_headers_with_existing(self, existing_df: pd.DataFrame, append_df: pd.DataFrame):
        if existing_df is None or existing_df.empty:
            return existing_df, append_df
        aligned_columns = list(existing_df.columns) + [c for c in append_df.columns if c not in existing_df.columns]
        return existing_df.reindex(columns=aligned_columns), append_df.reindex(columns=aligned_columns)

    async def append_boxscores_per_team(self, all_entries: list[list], final_headers: list[str], team_code: str):
        other_info_keys = [
            'time_of_game', 'attendance',
            'umpire_HP', 'umpire_1B', 'umpire_2B', 'umpire_3B', 'umpire_LF', 'umpire_RF'
        ]
        team_path = os.path.join("teamgamelogs", f"{team_code}_boxscores.csv")
        os.makedirs("teamgamelogs", exist_ok=True)
        if os.path.exists(team_path):
            existing_df = pd.read_csv(team_path, low_memory=False)
        else:
            existing_df = pd.DataFrame()

        # Build set of existing keys to avoid duplicates
        existing_keys = set()
        if not existing_df.empty and 'Date' in existing_df.columns and 'Boxscore URL' in existing_df.columns:
            existing_keys = set(zip(existing_df['Date'].astype(str), existing_df['Boxscore URL'].astype(str)))

        max_batters = 0
        max_pitchers = 0
        batter_headers_ref: list[str] = []
        pitcher_headers_ref: list[str] = []
        enhanced_entries = []

        # Reuse one page for speed
        page = await self.context.new_page()
        for i, entry in enumerate(all_entries, 1):
            url = entry[3]
            key = (str(entry[1]), str(entry[3])) if len(entry) > 3 else None
            if key and key in existing_keys:
                continue
            game_start_ts = time.time()
            if url and isinstance(url, str) and url.startswith('http'):
                lookup = self.get_team_name(team_code, entry[-2] if len(entry) > 1 else None)
                team_name = lookup[0] if isinstance(lookup, list) else lookup
                print(f"   → [{team_code}] Game {i}/{len(all_entries)} URL: {url}", flush=True)
                try:
                    data = await self.scrape_boxscore(url, team_name, page=page)
                except Exception as e:
                    # Handle page crash by recreating the page and retrying once
                    if 'Page crashed' in str(e) or 'Target crashed' in str(e):
                        try:
                            await page.close()
                        except Exception:
                            pass
                        page = await self.context.new_page()
                        data = await self.scrape_boxscore(url, team_name, page=page)
                    else:
                        raise
                batters_count = len(data['batter_stats'])
                pitchers_count = len(data['pitcher_stats'])
                if batters_count:
                    max_batters = max(max_batters, batters_count)
                    batter_headers_ref = data['batter_headers']
                if pitchers_count:
                    max_pitchers = max(max_pitchers, pitchers_count)
                    pitcher_headers_ref = data['pitcher_headers']
                row = entry.copy()
                row.extend([data.get('other_info', {}).get(k, '') for k in other_info_keys])
                for batter in data['batter_stats']:
                    row.extend(batter)
                row.extend([''] * (len(batter_headers_ref) * (max_batters - batters_count)))
                for pitcher in data['pitcher_stats']:
                    row.extend(pitcher)
                row.extend([''] * (len(pitcher_headers_ref) * (max_pitchers - pitchers_count)))
                enhanced_entries.append(row)
                print(f"      ✓ game {i}/{len(all_entries)} | {batters_count}B {pitchers_count}P | {(time.time()-game_start_ts):.2f}s", flush=True)
        try:
            await page.close()
        except Exception:
            pass

        if not enhanced_entries:
            return

        final_enhanced_headers = final_headers.copy()
        final_enhanced_headers.extend(other_info_keys)
        for i in range(1, max_batters + 1):
            for h in batter_headers_ref:
                final_enhanced_headers.append(f"batter_{i}_{h}")
        for i in range(1, max_pitchers + 1):
            for h in pitcher_headers_ref:
                final_enhanced_headers.append(f"pitcher_{i}_{h}")

        append_df = pd.DataFrame(enhanced_entries, columns=final_enhanced_headers)
        # Clean accidental columns
        append_df = append_df.loc[:, ~append_df.columns.str.startswith('Unnamed:')]
        if not existing_df.empty:
            existing_df, append_df = self._align_headers_with_existing(existing_df, append_df)
            result_df = pd.concat([existing_df, append_df], ignore_index=True)
            if 'Date' in result_df.columns and 'Boxscore URL' in result_df.columns:
                result_df.drop_duplicates(subset=['Date', 'Boxscore URL'], keep='last', inplace=True)
        else:
            result_df = append_df
        # Ensure Season is integer-like (no trailing .0)
        if 'Season' in result_df.columns:
            try:
                result_df['Season'] = pd.to_numeric(result_df['Season'], errors='coerce').astype('Int64')
            except Exception:
                pass
        result_df.to_csv(team_path, index=False)

    async def run(self):
        current_year = datetime.now().year
        for team_abbr in self.teams:
            team_t0 = time.time()
            print(f"\n== {team_abbr} incremental ==")
            team_path = os.path.join("teamgamelogs", f"{team_abbr}_boxscores.csv")
            if os.path.exists(team_path):
                try:
                    existing_team_df = pd.read_csv(team_path, low_memory=False)
                except Exception:
                    existing_team_df = pd.DataFrame()
            else:
                existing_team_df = pd.DataFrame()

            # Determine latest date/season from existing file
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

            # If the team folder/file doesn't exist, do a full backfill 2021 → up to 2025 (not beyond today)
            team_folder_exists = os.path.exists(os.path.join("teamgamelogs"))
            team_file_exists = os.path.exists(team_path)
            if not team_folder_exists or not team_file_exists:
                seasons_to_check = list(range(2021, min(2025, current_year) + 1))
            else:
                seasons_to_check = list(range(min_season, current_year + 1))
            per_season_dfs = []
            sched_t0 = time.time()
            for season in seasons_to_check:
                print(f"  📅 schedule {team_abbr} {season}...")
                df = await self.scrape_team_schedule(team_abbr, season)
                if df is None or df.empty:
                    print("    • no rows")
                    continue
                df['Season'] = season
                per_season_dfs.append(df)
            print(f"  ✔ schedules gathered | {len(per_season_dfs)} seasons | {(time.time()-sched_t0):.2f}s", flush=True)
            if not per_season_dfs:
                print("  • nothing to append")
                continue
            combined = pd.concat(per_season_dfs, ignore_index=True)
            # Do not consider future games; clamp to today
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
                continue
            helper_cols = ["Date_clean", "Date_parsed"]
            final_df = new_df.drop(columns=helper_cols, errors="ignore").copy()
            if 'Season' not in final_df.columns:
                final_df['Season'] = final_df.get('Season', datetime.now().year)
            final_headers = list(final_df.columns)
            entries = final_df.values.tolist()
            print(f"  ▶ new games: {len(entries)}")
            append_t0 = time.time()
            await self.append_boxscores_per_team(entries, final_headers, team_abbr)
            print(f"  ✔ appended {len(entries)} games | {(time.time()-append_t0):.2f}s", flush=True)
            print(f"✔ team {team_abbr} done | {(time.time()-team_t0):.2f}s", flush=True)


async def main():
    start_all = time.time()
    updater = PlaywrightMLBIncremental()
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
        print(f"✔ cleanup complete | {(time.time()-t2):.2f}s")
        print(f"🏁 total elapsed | {(time.time()-start_all):.2f}s")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    asyncio.run(main())


