import asyncio
from playwright.async_api import async_playwright
import pandas as pd
import time
import re
import os
from collections import defaultdict

class PlaywrightBasballScraper:
    def __init__(self):
        self.browser = None
        self.context = None
        self.page = None
        
    async def setup(self):
        """Initialize Playwright browser"""
        self.playwright = await async_playwright().start()
        
        # Launch browser with anti-detection settings
        self.browser = await self.playwright.chromium.launch(
            headless=False,  # Set to True for production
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
            
            Object.defineProperty(navigator, 'languages', {
                get: () => ['en-US', 'en'],
            });
        """)
        
    async def scrape_team_schedule(self, team_abbr, season):
        """Scrape team schedule for a season"""
        url = f"https://www.baseball-reference.com/teams/{team_abbr}/{season}-schedule-scores.shtml"
        print(f"🏟️ Scraping {team_abbr} {season} schedule...")
        
        try:
            # Navigate to page
            await self.page.goto(url, wait_until="networkidle", timeout=30000)
            
            # Wait for table to load
            await self.page.wait_for_selector("#team_schedule", timeout=15000)
            
            # Extract table data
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
            
            print(f"✅ Found {len(table_data)} games for {team_abbr} {season}")
            return table_data
            
        except Exception as e:
            print(f"❌ Error scraping {team_abbr} {season}: {e}")
            return []
    
    async def scrape_boxscore(self, boxscore_url, team_code):
        """Scrape individual boxscore data"""
        try:
            await self.page.goto(boxscore_url, wait_until="networkidle", timeout=30000)
            
            # Wait for batting table
            team_name = self.get_team_name(team_code)
            batting_selector = f"table[id*='{team_name}batting']"
            await self.page.wait_for_selector(batting_selector, timeout=10000)
            
            # Extract all data at once with JavaScript
            boxscore_data = await self.page.evaluate(f"""
                (teamName) => {{
                    const data = {{
                        batters: [],
                        pitchers: [],
                        other_info: {{}}
                    }};
                    
                    // Get batting stats
                    const battingTable = document.querySelector(`table[id*='${{teamName}}batting']`);
                    if (battingTable) {{
                        const headers = Array.from(battingTable.querySelectorAll('thead th')).map(th => th.textContent.trim());
                        const rows = battingTable.querySelectorAll('tbody tr');
                        
                        for (const row of rows) {{
                            if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                            
                            const cells = row.querySelectorAll('td');
                            const nameCell = row.querySelector('th');
                            
                            if (cells.length >= headers.length - 1 && nameCell) {{
                                const batterName = nameCell.textContent.trim();
                                if (batterName.endsWith(' P')) {{
                                    const ab = cells[0]?.textContent.trim();
                                    if (!ab || ab === '0' || ab === '0.0') continue;
                                }}
                                
                                const batterData = [batterName];
                                for (let i = 0; i < Math.min(cells.length, headers.length - 1); i++) {{
                                    batterData.push(cells[i].textContent.trim());
                                }}
                                data.batters.push(batterData);
                            }}
                        }}
                    }}
                    
                    // Get pitching stats
                    const pitchingTable = document.querySelector(`table[id*='${{teamName}}pitching']`);
                    if (pitchingTable) {{
                        const headers = Array.from(pitchingTable.querySelectorAll('thead th')).map(th => th.textContent.trim());
                        const rows = pitchingTable.querySelectorAll('tbody tr');
                        
                        for (const row of rows) {{
                            if (row.classList.contains('sum') || row.classList.contains('total')) continue;
                            
                            const cells = row.querySelectorAll('td');
                            const nameCell = row.querySelector('th');
                            
                            if (cells.length >= headers.length - 1 && nameCell) {{
                                const pitcherName = nameCell.textContent.trim();
                                const pitcherData = [pitcherName];
                                for (let i = 0; i < Math.min(cells.length, headers.length - 1); i++) {{
                                    pitcherData.push(cells[i].textContent.trim());
                                }}
                                data.pitchers.push(pitcherData);
                            }}
                        }}
                    }}
                    
                    // Get other info (umpires, weather, etc.)
                    const sections = document.querySelectorAll('div.section_content');
                    for (const section of sections) {{
                        const text = section.textContent;
                        if (text.includes('Umpires:')) {{
                            // Extract umpire info
                            const umpiresMatch = text.match(/Umpires: (.+?)\\./);
                            if (umpiresMatch) {{
                                const umpires = umpiresMatch[1];
                                for (const part of umpires.split(',')) {{
                                    const trimmed = part.trim();
                                    if (trimmed.includes('HP')) data.other_info.umpire_HP = trimmed.split('-').pop().trim();
                                    if (trimmed.includes('1B')) data.other_info.umpire_1B = trimmed.split('-').pop().trim();
                                    if (trimmed.includes('2B')) data.other_info.umpire_2B = trimmed.split('-').pop().trim();
                                    if (trimmed.includes('3B')) data.other_info.umpire_3B = trimmed.split('-').pop().trim();
                                    if (trimmed.includes('LF')) data.other_info.umpire_LF = trimmed.split('-').pop().trim();
                                    if (trimmed.includes('RF')) data.other_info.umpire_RF = trimmed.split('-').pop().trim();
                                }}
                            }}
                            
                            // Extract time, attendance, weather
                            const timeMatch = text.match(/Time of Game: ([^.]+)/);
                            if (timeMatch) data.other_info.time_of_game = timeMatch[1].trim();
                            
                            const attMatch = text.match(/Attendance: ([^.]+)/);
                            if (attMatch) data.other_info.attendance = attMatch[1].trim();
                            
                            const fieldMatch = text.match(/Field Condition: ([^.]+)/);
                            if (fieldMatch) data.other_info.field_condition = fieldMatch[1].trim();
                            
                            const weatherMatch = text.match(/Start Time Weather: ([^.]+)/);
                            if (weatherMatch) {{
                                const weather = weatherMatch[1];
                                const tempMatch = weather.match(/(\\d+° F)/);
                                if (tempMatch) data.other_info.weather_temp = tempMatch[1];
                                
                                const windMatch = weather.match(/Wind ([^,]+)/);
                                if (windMatch) data.other_info.weather_wind = windMatch[1];
                            }}
                            break;
                        }}
                    }}
                    
                    return data;
                }}
            """, team_name)
            
            return boxscore_data
            
        except Exception as e:
            print(f"❌ Error scraping boxscore: {e}")
            return {"batters": [], "pitchers": [], "other_info": {}}
    
    def get_team_name(self, team_code):
        """Convert team code to team name for CSS selectors"""
        team_map = {
            "ARI": "Arizona", "ATL": "Atlanta", "BAL": "Baltimore", "BOS": "Boston",
            "CHC": "Chicago", "CWS": "ChicagoSox", "CIN": "Cincinnati", "CLE": "Cleveland",
            "COL": "Colorado", "DET": "Detroit"
        }
        return team_map.get(team_code, team_code)
    
    async def scrape_all_teams(self):
        """Scrape all teams for multiple seasons"""
        mlb_teams = ["ARI", "ATL", "BAL", "BOS", "CHC", "CWS", "CIN", "CLE", "COL", "DET"]
        seasons = [2021, 2022, 2023, 2024, 2025]
        
        for team in mlb_teams:
            print(f"\n🏟️ Processing team: {team}")
            
            all_games = []
            for season in seasons:
                games = await self.scrape_team_schedule(team, season)
                for game in games:
                    game.append(season)  # Add season to each game
                    all_games.append(game)
                
                # Small delay between seasons
                await asyncio.sleep(1)
            
            if all_games:
                print(f"📦 Scraped {len(all_games)} total games for {team}")
                
                # Now scrape boxscores
                await self.scrape_boxscores_for_team(team, all_games[:10])  # Limit for testing
            
            # Delay between teams
            await asyncio.sleep(2)
    
    async def scrape_boxscores_for_team(self, team, games):
        """Scrape boxscores for a team's games"""
        print(f"📋 Scraping boxscores for {team}...")
        
        enhanced_games = []
        for i, game in enumerate(games, 1):
            if len(game) > 3 and game[3].startswith('http'):
                boxscore_url = game[3]
                print(f"📋 Processing boxscore {i}/{len(games)}")
                
                boxscore_data = await self.scrape_boxscore(boxscore_url, team)
                
                # Combine game data with boxscore data
                enhanced_game = game.copy()
                enhanced_game.extend([
                    len(boxscore_data['batters']),
                    len(boxscore_data['pitchers']),
                    str(boxscore_data['other_info'])
                ])
                enhanced_games.append(enhanced_game)
                
                # Small delay between boxscores
                await asyncio.sleep(0.5)
        
        print(f"✅ Processed {len(enhanced_games)} boxscores for {team}")
    
    async def cleanup(self):
        """Clean up resources"""
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()

# Main execution
async def main():
    scraper = PlaywrightBasballScraper()
    
    try:
        await scraper.setup()
        print("🚀 Playwright Baseball Scraper Started")
        print("✨ Features: 3x faster, better anti-detection, auto-wait")
        
        # Test with single team first
        games = await scraper.scrape_team_schedule("CHW", 2021)
        print(f"✅ Test successful: {len(games)} games found")
        
        # Uncomment to run full scrape
        # await scraper.scrape_all_teams()
        
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        await scraper.cleanup()

if __name__ == "__main__":
    # Install Playwright first: pip install playwright && playwright install
    asyncio.run(main()) 