import asyncio
from playwright.async_api import async_playwright
from collections import defaultdict
import pandas as pd
import time
import re
import os
import sys
import requests
try:
    from lxml import html as lxml_html
    _LXML_OK = True
except Exception:
    _LXML_OK = False
 


class PlaywrightMLBScraper:
    def __init__(self):
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        
    async def _wait_for_rate_slot(self):
        """No-op rate limiter to maintain compatibility after revert."""
        return

        
    async def setup(self):
        """Initialize Playwright browser"""
        # Ensure Windows console handles unicode
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
        print("🚀 MLB SCRAPER - Playwright Edition")
        print("✨ Features: 3x faster, better anti-detection, auto-wait")
        
        self.playwright = await async_playwright().start()
        
        # Launch browser with anti-detection settings
        self.browser = await self.playwright.chromium.launch(
            headless=False,  # Visible browser as before
            args=[
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-blink-features=AutomationControlled",
                "--disable-web-security",
                "--disable-features=VizDisplayCompositor"
            ]
        )
        
        # Create context with realistic settings
        self.context = await self.browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
            timezone_id="America/New_York"
        )

        # Create page
        self.page = await self.context.new_page()
        
        # Add JavaScript to hide automation indicators
        await self.page.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined,
            });
            
            window.chrome = {
                runtime: {},
            };
            
            Object.defineProperty(navigator, 'plugins', {
                get: () => [1, 2, 3, 4, 5],
            });
        """)

    async def _reset_page(self):
        try:
            if self.page:
                try:
                    await self.page.close()
                except Exception:
                    pass
            self.page = await self.context.new_page()
            await self.page.add_init_script("""
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined,
                });
                window.chrome = { runtime: {} };
                Object.defineProperty(navigator, 'plugins', {
                    get: () => [1, 2, 3, 4, 5],
                });
            """)
        except Exception as _:
            pass

    async def _reset_context(self):
        try:
            # Close existing page
            if self.page:
                try:
                    await self.page.close()
                except Exception:
                    pass
                self.page = None
            # Close and recreate context
            if self.context:
                try:
                    await self.context.close()
                except Exception:
                    pass
                self.context = None
            # Recreate context and page
            self.context = await self.browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
                viewport={"width": 1920, "height": 1080},
                locale="en-US",
                timezone_id="America/New_York"
            )
            self.page = await self.context.new_page()
            await self.page.add_init_script("""
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined,
                });
                window.chrome = { runtime: {} };
                Object.defineProperty(navigator, 'plugins', {
                    get: () => [1, 2, 3, 4, 5],
                });
            """)
        except Exception:
            pass

    

    

    
        
    async def scrape_team_schedule(self, team_abbr, season, max_retries=3):
        """Scrape team schedule for a season with retry logic"""
        url = f"https://www.baseball-reference.com/teams/{team_abbr}/{season}-schedule-scores.shtml"
        print(f"📊 Scraping {team_abbr} {season} schedule...")
        
        # First try lightweight HTTP parse to avoid browser crashes
        if _LXML_OK:
            try:
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
                    "Referer": "https://www.baseball-reference.com/",
                }
                resp = requests.get(url, headers=headers, timeout=30)
                if resp.status_code == 200 and resp.text:
                    root = lxml_html.fromstring(resp.content)
                    table = root.get_element_by_id('team_schedule', default=None)
                    results = []
                    if table is not None:
                        tbody = table.xpath('.//tbody')[0] if table.xpath('.//tbody') else None
                        if tbody is not None:
                            for row in tbody.xpath('./tr'):
                                # Skip non-data rows
                                cells = row.xpath('./th|./td')
                                if not cells:
                                    continue
                                row_data = []
                                box_url = ''
                                for cell in cells:
                                    link = cell.xpath('.//a')
                                    if link and (link[0].text_content() or '').strip() == 'boxscore':
                                        href = link[0].get('href') or ''
                                        if href and href.startswith('/'):
                                            box_url = f"https://www.baseball-reference.com{href}"
                                        elif href:
                                            box_url = href
                                        row_data.append('boxscore')
                                    else:
                                        row_data.append((cell.text_content() or '').strip())
                                if box_url:
                                    # Insert URL in position 3 to match expected headers
                                    row_data.insert(3, box_url)
                                if len(row_data) >= 5:
                                    results.append(row_data)
                    if results:
                        print(f"✅ (HTTP) Scraped {len(results)} games from {team_abbr} {season}")
                        return results
            except Exception:
                # Fall back to Playwright path below
                pass
        
        for attempt in range(max_retries):
            try:
                print(f"🌐 Loading {url} (attempt {attempt + 1}/{max_retries})")
                await self._wait_for_rate_slot()
                try:
                    response = await self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
                except Exception:
                    # If the page crashed, recreate a new page and retry within this attempt
                    try:
                        await self.page.close()
                    except Exception:
                        pass
                    self.page = await self.context.new_page()
                    response = await self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
                if response and response.status == 429:
                    retry_after = None
                    try:
                        headers = response.headers if hasattr(response, 'headers') else None
                        if headers:
                            retry_after = headers.get('retry-after') or headers.get('Retry-After')
                    except Exception:
                        retry_after = None
                    sleep_for = int(float(retry_after)) if retry_after else (5 * (attempt + 1))
                    print(f"⏳ Rate limited on schedule page. Sleeping {sleep_for}s before retry...")
                    await asyncio.sleep(sleep_for)
                    continue
                
                # Add a delay to let page fully load
                await asyncio.sleep(1)
                
                # Wait for table to load with longer timeout
                await self.page.wait_for_selector("#team_schedule", timeout=30000)
                
                # Add another small delay
                await asyncio.sleep(1)
                
                # Extract table data using JavaScript
                table_data = await self.page.evaluate("""
                    () => {
                        const table = document.getElementById('team_schedule');
                        if (!table) return [];
                        
                        const rows = [];
                        const tbody = table.querySelector('tbody');
                        if (!tbody) return [];
                        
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
                            
                            if (boxscoreUrl) {
                                rowData.splice(3, 0, boxscoreUrl);
                            }
                            
                            if (rowData.length >= 5) {
                                rows.push(rowData);
                            }
                        }
                        return rows;
                    }
                """)
                
                print(f"✅ Scraped {len(table_data)} games from {team_abbr} {season}")
                return table_data
                
            except Exception as e:
                msg = str(e)
                print(f"⚠️ Attempt {attempt + 1} failed: {msg[:100]}...")
                if 'Page crashed' in msg or 'Target crashed' in msg:
                    print("🔧 Detected crashed page. Reinitializing browser context...")
                    await self._reset_context()
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5  # Increasing delay: 5s, 10s, 15s
                    print(f"🔄 Waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                    
                    # Try to refresh the page context
                    try:
                        await self.page.reload(wait_until="domcontentloaded", timeout=30000)
                        await asyncio.sleep(1)
                    except:
                        pass
        
        print(f"❌ Failed to scrape {team_abbr} {season} after {max_retries} attempts")
        return []

    async def scrape_boxscore(self, boxscore_url, team_name, max_retries=2):
        """Scrape individual boxscore data with retry logic"""
        for attempt in range(max_retries):
            try:
                # Navigate with longer timeout and less strict wait condition
                await self.page.goto(boxscore_url, wait_until="domcontentloaded", timeout=60000)
                
                # Add delay to let page load
                await asyncio.sleep(1)
                
                # IMMEDIATELY detect correct Cleveland name before doing anything else
                actual_team_name = team_name
                if team_name in ["ClevelandIndians", "ClevelandGuardians"]:
                    # Quick check for Cleveland tables
                    table_ids = await self.page.evaluate("""
                        () => {
                            const tables = document.querySelectorAll('table[id]');
                            return Array.from(tables).map(t => t.id);
                        }
                    """)
                    
                    if any("ClevelandGuardians" in table_id for table_id in table_ids):
                        actual_team_name = "ClevelandGuardians"
                        print(f"🔍 Detected: ClevelandGuardians (skipping Indians)")
                    elif any("ClevelandIndians" in table_id for table_id in table_ids):
                        actual_team_name = "ClevelandIndians" 
                        print(f"🔍 Detected: ClevelandIndians (skipping Guardians)")
                    else:
                        print(f"⚠️ No Cleveland tables found")
                        raise Exception("No Cleveland tables found")
                
                # Now use the correct name directly
                batting_selector = f"table[id*='{actual_team_name}batting']"
                await self.page.wait_for_selector(batting_selector, timeout=5000)
                
                # Add small delay before extraction
                await asyncio.sleep(1)
                
                # Extract all data at once with JavaScript - much faster!
                boxscore_data = await self.page.evaluate(f"""
                    (teamName) => {{
                        const data = {{
                            batter_headers: [],
                            batter_stats: [],
                            pitcher_headers: [],
                            pitcher_stats: [],
                            other_info: {{
                                umpire_HP: '', umpire_1B: '', umpire_2B: '', umpire_3B: '', 
                                umpire_LF: '', umpire_RF: '', time_of_game: '', attendance: '',
                                field_condition: '', weather_temp: '', weather_wind: '', 
                                weather_sky: '', weather_precip: ''
                            }}
                        }};
                        
                        // Get batting stats - only for OUR team
                        const battingTable = document.querySelector(`table[id*='${{teamName}}batting']`);
                        if (battingTable) {{
                            const headers = Array.from(battingTable.querySelectorAll('thead th')).map(th => th.textContent.trim()).filter(h => h);
                            data.batter_headers = headers.filter((h, i) => i === 0 || h !== headers[i-1]);
                            
                            const rows = battingTable.querySelectorAll('tbody tr');
                            for (const row of rows) {{
                                if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                                
                                const cells = row.querySelectorAll('td');
                                const nameCell = row.querySelector('th');
                                
                                if (cells.length >= data.batter_headers.length - 1 && nameCell) {{
                                    const batterName = nameCell.textContent.trim();
                                    if (batterName.endsWith(' P')) {{
                                        const ab = cells[0]?.textContent.trim();
                                        if (!ab || ab === '0' || ab === '0.0') continue;
                                    }}
                                    
                                    const batterData = [batterName];
                                    for (let i = 0; i < Math.min(cells.length, data.batter_headers.length - 1); i++) {{
                                        batterData.push(cells[i].textContent.trim());
                                    }}
                                    data.batter_stats.push(batterData);
                                }}
                            }}
                        }}
                        
                        // Get pitching stats - only for OUR team
                        const pitchingTable = document.querySelector(`table[id*='${{teamName}}pitching']`);
                        if (pitchingTable) {{
                            const headers = Array.from(pitchingTable.querySelectorAll('thead th')).map(th => th.textContent.trim()).filter(h => h);
                            data.pitcher_headers = headers.filter((h, i) => i === 0 || h !== headers[i-1]);
                            
                            const rows = pitchingTable.querySelectorAll('tbody tr');
                            for (const row of rows) {{
                                if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                                
                                const cells = row.querySelectorAll('td');
                                const nameCell = row.querySelector('th');
                                
                                if (cells.length >= data.pitcher_headers.length - 1 && nameCell) {{
                                    const pitcherName = nameCell.textContent.trim();
                                    const pitcherData = [pitcherName];
                                    for (let i = 0; i < Math.min(cells.length, data.pitcher_headers.length - 1); i++) {{
                                        pitcherData.push(cells[i].textContent.trim());
                                    }}
                                    data.pitcher_stats.push(pitcherData);
                                }}
                            }}
                        }}
                        
                        return data;
                    }}
                """, actual_team_name)
                
                # Extract other game info (umpires, weather, etc.), including comment-wrapped content
                other_info = await self.page.evaluate("""
                    () => {
                        const normalize = (s) => (s || '').replace(/\s+/g, ' ').trim();
                        const result = {
                            umpire_HP: '', umpire_1B: '', umpire_2B: '', umpire_3B: '',
                            umpire_LF: '', umpire_RF: '', time_of_game: '', attendance: '',
                            field_condition: '', weather_temp: '', weather_wind: '',
                            weather_sky: '', weather_precip: ''
                        };

                        const applyLine = (line) => {
                            const raw = normalize(line);
                            if (!raw) return;
                            const lower = raw.toLowerCase();

                            if (lower.startsWith('umpires')) {
                                const afterColon = raw.split(':').slice(1).join(':');
                                const parts = afterColon.split(/;|,\s*(?=(?:HP|1B|2B|3B|LF|RF)\b)/i);
                                for (const p of parts) {
                                    const seg = normalize(p);
                                    const m = seg.match(/^(hp|1b|2b|3b|lf|rf)\s*[-:]\s*(.+)$/i) || seg.match(/\b(HP|1B|2B|3B|LF|RF)\b\s*[-:]\s*(.+)/i);
                                    if (m) {
                                        const key = m[1].toUpperCase();
                                        const name = m[2].replace(/,+$/, '').trim();
                                        if (key === 'HP') result.umpire_HP = name;
                                        if (key === '1B') result.umpire_1B = name;
                                        if (key === '2B') result.umpire_2B = name;
                                        if (key === '3B') result.umpire_3B = name;
                                        if (key === 'LF') result.umpire_LF = name;
                                        if (key === 'RF') result.umpire_RF = name;
                                    }
                                }
                                return;
                            }

                            if (lower.startsWith('time of game') || lower.startsWith('time')) {
                                const m = raw.split(':');
                                if (m.length > 1) result.time_of_game = normalize(m.slice(1).join(':'));
                                return;
                            }

                            if (lower.startsWith('attendance')) {
                                const m = raw.split(':');
                                if (m.length > 1) result.attendance = normalize(m.slice(1).join(':'));
                                return;
                            }

                            if (lower.startsWith('field condition') || lower.startsWith('field')) {
                                const m = raw.split(':');
                                if (m.length > 1) result.field_condition = normalize(m.slice(1).join(':'));
                                return;
                            }

                            if (lower.startsWith('weather')) {
                                const after = normalize(raw.split(':').slice(1).join(':'));
                                const tempMatch = after.match(/(\d{2,3})\s*(?:°|degrees|deg|f)\b/i);
                                if (tempMatch) result.weather_temp = tempMatch[1];
                                const skyMatch = after.match(/\b(clear|cloudy|overcast|sunny|partly cloudy|mostly cloudy|rain|drizzle|snow|showers)\b/i);
                                if (skyMatch) {
                                    result.weather_sky = skyMatch[1][0].toUpperCase() + skyMatch[1].slice(1);
                                    if (/rain|drizzle|snow|showers/i.test(skyMatch[1])) result.weather_precip = result.weather_precip || result.weather_sky;
                                }
                                const windMatch = after.match(/wind[^,;]*?(\d+\s*mph[^,;]*)/i) || after.match(/\b(\d+\s*mph[^,;]*)\b/i);
                                if (windMatch) result.weather_wind = windMatch[1].trim();
                                return;
                            }

                            if (lower.startsWith('wind')) {
                                const m = raw.split(':');
                                if (m.length > 1) result.weather_wind = normalize(m.slice(1).join(':'));
                                return;
                            }

                            if (lower.startsWith('sky')) {
                                const m = raw.split(':');
                                if (m.length > 1) result.weather_sky = normalize(m.slice(1).join(':'));
                            }
                        };

                        const tryFromRoot = (root) => {
                            const ul = root.querySelector('ul.game_info') || root.querySelector('#game_info ul') || root.querySelector('#game_info');
                            if (!ul) return false;
                            const items = ul.tagName && ul.tagName.toLowerCase() === 'ul' ? Array.from(ul.querySelectorAll('li')) : [];
                            if (items.length) {
                                for (const li of items) applyLine(li.textContent || '');
                            } else {
                                const blockText = normalize(ul.textContent || '');
                                if (blockText) {
                                    // Important: use escaped backslashes so Python doesn't turn \n into a newline
                                    for (const part of blockText.split(/\\n|\\.|;|\\|/g)) applyLine(part);
                                }
                            }
                            return true;
                        };

                        if (tryFromRoot(document)) return result;

                        const walker = document.createTreeWalker(document, NodeFilter.SHOW_COMMENT, null);
                        let node;
                        while ((node = walker.nextNode())) {
                            if (node.data && /game_info/i.test(node.data)) {
                                const temp = document.createElement('div');
                                temp.innerHTML = node.data;
                                if (tryFromRoot(temp)) return result;
                            }
                        }

                        return result;
                    }
                """)

                boxscore_data["other_info"] = other_info

                return boxscore_data
                
            except Exception as e:
                msg = str(e)
                print(f"⚠️ Boxscore attempt {attempt + 1} failed: {msg[:100]}...")
                if 'Page crashed' in msg or 'Target crashed' in msg:
                    print("🔧 Detected crashed page during boxscore. Reinitializing browser context...")
                    await self._reset_context()
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)
        
        print(f"❌ Failed to scrape boxscore after {max_retries} attempts")
        return {
            "batter_headers": [], "batter_stats": [], "pitcher_headers": [], "pitcher_stats": [],
            "other_info": {k: '' for k in ['umpire_HP', 'umpire_1B', 'umpire_2B', 'umpire_3B', 'umpire_LF', 'umpire_RF',
                                           'time_of_game', 'attendance', 'field_condition', 'weather_temp', 
                                           'weather_wind', 'weather_sky', 'weather_precip']}
        }

    def get_team_name(self, team_code, year=None):
        """Convert team code to team name for CSS selectors"""
        team_map = {
    "ARI": "ArizonaDiamondbacks",
    "ATL": "AtlantaBraves",
        }
        
        # Handle Cleveland - return both possible names to try
        if team_code == "CLE":
            return ["ClevelandIndians", "ClevelandGuardians"]
        
        return team_map.get(team_code, team_code).replace(" ", "")

    async def scrape_maintable(self):
        """Main scraping function"""
        job_start = time.time()
        final_headers = [
            'Gm#', 'Date', 'Boxscore', 'Boxscore URL', 'Tm', 'At', 'Opp', 'W/L', 'R', 'RA', 'Inn',
            'W-L', 'Rank', 'GB', 'Win', 'Loss', 'Save', 'Time', 'D/N', 'Attendance',
            'cLI', 'Streak', 'Orig. Scheduled', 'Season', 'Num_Batters'
        ]
        
        print("🚀 Starting team-by-team scraping (skipping CSV loading)...")
        
        mlb_team_map = {
    "ARI": "ArizonaDiamondbacks",
    "ATL": "AtlantaBraves",
        }
        seasons = [2021, 2022, 2023, 2024, 2025]

        # Original sequential scrape by team/season
        all_entries = []
        for team_abbr in mlb_team_map:
            team_entries = []
            for season in seasons:
                games = await self.scrape_team_schedule(team_abbr, season)
                for game in games:
                    full_row = game + [season, 0]
                    if len(full_row) == len(final_headers):
                        team_entries.append(full_row)
                await asyncio.sleep(1)
            all_entries.extend(team_entries)
            print(f"📦 Finished {team_abbr}: {len(team_entries)} total games")

        if all_entries:
            # Save simple logs
            df = pd.DataFrame(all_entries, columns=final_headers)
            df.to_csv("simple_team_logs.csv", index=False)
            print(f"✅ Saved {len(all_entries)} games to simple_team_logs.csv")
            
            # Now scrape boxscores
            await self.scrape_boxscores(all_entries, final_headers)
        total_elapsed = time.time() - job_start
        print(f"🏁 Entire run complete in {total_elapsed/60:.2f} minutes ({total_elapsed:.1f}s)")

    async def scrape_boxscores(self, all_entries, final_headers):
        """Scrape boxscores for all games"""
        stage_start = time.time()
        # Check if enhanced logs already exist
        if os.path.exists("enhanced_team_logs.csv"):
            print("📋 Enhanced boxscore data already exists - skipping boxscore scraping")
            return

        other_info_keys = [
            'umpire_HP', 'umpire_1B', 'umpire_2B', 'umpire_3B', 'umpire_LF', 'umpire_RF',
            'time_of_game', 'attendance', 'field_condition', 'weather_temp', 'weather_wind',
            'weather_sky', 'weather_precip'
        ]

        print("🏟️ Starting boxscore scraping...")

        # Organize entries by team
        team_entries = defaultdict(list)
        for entry in all_entries:
            entry_team = entry[4]
            team_entries[entry_team].append(entry)

        os.makedirs("boxstats", exist_ok=True)

        for team_code, entries in team_entries.items():
            print(f"\n🔄 {team_code} | {len(entries)} games")

            max_batters = 0
            max_pitchers = 0
            batter_headers_ref = []
            pitcher_headers_ref = []
            enhanced_entries = []

            for i, entry in enumerate(entries, 1):
                start_time = time.time()
                url = entry[3]
                
                # Get the year from this specific entry (season is at index -2)
                year = entry[-2] if len(entry) > 1 else None
                team_names_to_try = self.get_team_name(team_code, year)
                
                # Handle both single names and lists of names  
                if isinstance(team_names_to_try, str):
                    team_names_to_try = [team_names_to_try]

                other_info = {k: '' for k in other_info_keys}
                boxscore_loaded = False
                
                # Try to scrape boxscore
                if url and url.startswith('http'):
                    # Just use the first team name - scrape_boxscore will detect the correct one
                    team_name = team_names_to_try[0]
                    
                    try:
                        boxscore_data = await self.scrape_boxscore(url, team_name)
                        
                        # Check if we actually got useful data
                        batters_count = len(boxscore_data['batter_stats'])
                        pitchers_count = len(boxscore_data['pitcher_stats'])
                        
                        # If we got no data, skip this game
                        if batters_count == 0 and pitchers_count == 0:
                            print(f"   ⚠️ No data found for {team_code}")
                        else:
                            if batters_count > max_batters:
                                max_batters = batters_count
                                batter_headers_ref = boxscore_data['batter_headers']
                            if pitchers_count > max_pitchers:
                                max_pitchers = pitchers_count
                                pitcher_headers_ref = boxscore_data['pitcher_headers']

                            row = entry.copy()
                            row.extend([boxscore_data['other_info'].get(k, '') for k in other_info_keys])

                            for batter in boxscore_data['batter_stats']:
                                row.extend(batter)
                            row.extend([''] * (len(batter_headers_ref) * (max_batters - batters_count)))

                            for pitcher in boxscore_data['pitcher_stats']:
                                row.extend(pitcher)
                            row.extend([''] * (len(pitcher_headers_ref) * (max_pitchers - pitchers_count)))

                            enhanced_entries.append(row)
                            boxscore_loaded = True
                            
                            # Success output
                            elapsed = time.time() - start_time
                            print(f"   ✅ Game {i:>3}/{len(entries)} | {batters_count}B, {pitchers_count}P | {elapsed:.1f}s | {team_code}")
                            
                    except Exception as e:
                        elapsed = time.time() - start_time
                        print(f"   ❌ Game {i:>3}/{len(entries)} | Failed: {str(e)[:50]}... | {elapsed:.1f}s | {team_code}")

                if not boxscore_loaded:
                    # Add empty row for failed boxscore
                    row = entry.copy()
                    row.extend([''] * len(other_info_keys))
                    row.extend([''] * (len(batter_headers_ref) * max_batters))
                    row.extend([''] * (len(pitcher_headers_ref) * max_pitchers))
                    enhanced_entries.append(row)

                # Small delay between boxscores - increased for reliability
                await asyncio.sleep(1)

            # Build final headers and save
            final_enhanced_headers = final_headers.copy()
            final_enhanced_headers.extend(other_info_keys)
            for i in range(1, max_batters + 1):
                for h in batter_headers_ref:
                    final_enhanced_headers.append(f"batter_{i}_{h}")
            for i in range(1, max_pitchers + 1):
                for h in pitcher_headers_ref:
                    final_enhanced_headers.append(f"pitcher_{i}_{h}")

            df = pd.DataFrame(enhanced_entries, columns=final_enhanced_headers)
            output_path = f"./boxstats/{team_code}_boxscores.csv"
            df.to_csv(output_path, index=False)

            print(f"📦 {team_code} Complete | {len(df)} games | Max: {max_batters}B/{max_pitchers}P | Saved: {output_path}")
            print()

        # Save combined enhanced logs
        print("📊 Building final combined dataset...")
        all_enhanced = []
        
        for team_code in team_entries.keys():
            team_file = f"./boxstats/{team_code}_boxscores.csv"
            if os.path.exists(team_file):
                team_df = pd.read_csv(team_file)
                all_enhanced.extend(team_df.values.tolist())

        if all_enhanced:
            # Use headers from first team file
            first_team = list(team_entries.keys())[0]
            first_file = f"./teamgamelogs/{first_team}_boxscores.csv"
            if os.path.exists(first_file):
                sample_df = pd.read_csv(first_file)
                combined_headers = sample_df.columns.tolist()
                
                combined_df = pd.DataFrame(all_enhanced, columns=combined_headers)
                combined_df.to_csv("enhanced_team_logs.csv", index=False)
                print(f"✅ Saved combined enhanced dataset: {len(combined_df)} total games")
        stage_elapsed = time.time() - stage_start
        print(f"⏱️ Boxscore stage complete in {stage_elapsed/60:.2f} minutes ({stage_elapsed:.1f}s)")

    async def cleanup(self):
        """Clean up resources"""
        # Unroute any remaining pages to avoid EPIPE during shutdown
        try:
            if self.context:
                for p, handler in list(self._page_route_handlers.items()):
                    try:
                        await p.unroute("**/*", handler)
                    except Exception:
                        pass
                self._page_route_handlers.clear()
        except Exception:
            pass
        if self.browser:
            try:
                await self.browser.close()
            except Exception:
                pass
        if self.playwright:
            try:
                await self.playwright.stop()
            except Exception:
                pass


async def main():
    """Main execution function"""
    scraper = PlaywrightMLBScraper()
    
    try:
        await scraper.setup()
        await scraper.scrape_maintable()
        
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        await scraper.cleanup()


if __name__ == "__main__":
    # Check startup status
    if os.path.exists("enhanced_team_logs.csv"):
        print("📋 Status: Enhanced boxscore data already exists")
    elif os.path.exists("simple_team_logs.csv"):
        print("📋 Status: Simple team logs exist, will scrape boxscores")
    else:
        print("📋 Status: Starting fresh scrape - will get team schedules then boxscores")
    
    asyncio.run(main())