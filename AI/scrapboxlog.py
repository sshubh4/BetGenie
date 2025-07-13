from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
import pandas as pd
import time
import undetected_chromedriver as uc
import threading
import re


def safe_quit_driver(driver, timeout=3):
    try:
        driver.quit()
    except Exception as e:
        try:
            driver.close()
        except:
            pass
        # Suppress the invalid handle errors
        if "handle is invalid" not in str(e).lower():
            pass


def get_driver():
    options = uc.ChromeOptions()
    options.add_argument("--disable-gpu")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--log-level=3")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
    driver = uc.Chrome(options=options)
    return driver


def load_url_with_retry(driver, url, retries=3):
    for attempt in range(retries):
        try:
            driver.get(url)
            return True
        except TimeoutException:
            time.sleep(1)
        except WebDriverException:
            return False
    return False


def wait_for_table(driver, timeout=20):
    try:
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.ID, "team_schedule"))
        )
        return True
    except:
        return False


def extract_table_data(driver):
    try:
        table = driver.find_element(By.ID, "team_schedule")
        body = table.find_element(By.TAG_NAME, "tbody")
        row_elems = body.find_elements(By.TAG_NAME, "tr")

        rows = []
        for row in row_elems:
            cols = row.find_elements(By.XPATH, ".//th | .//td")
            cell_texts = []
            boxscore_url = ''
            for col in cols:
                try:
                    a = col.find_element(By.TAG_NAME, "a")
                    if a.text.strip() == "boxscore":
                        boxscore_url = a.get_attribute("href")
                        cell_texts.append("boxscore")
                        continue
                except:
                    pass
                cell_texts.append(col.text.strip())
            if boxscore_url:
                cell_texts.insert(3, boxscore_url)
            if len(cell_texts) >= 5:
                rows.append(cell_texts)
        return [], rows if rows else ([], [])
    except:
        return [], []


mlb_team_map = {
    "ARI": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHC": "Chicago Cubs",
    "CWS": "Chicago White Sox",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",
    "COL": "Colorado Rockies",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KC": "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "LAD": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NYM": "New York Mets",
    "NYY": "New York Yankees",
    "OAK": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SD": "San Diego Padres",
    "SF": "San Francisco Giants",
    "SEA": "Seattle Mariners",
    "STL": "St. Louis Cardinals",
    "TB": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WSH": "Washington Nationals"
}
seasons = [2021, 2022, 2023, 2024, 2025]


def scrape_maintable():
    all_entries = []
    final_headers = [
        'Gm#', 'Date', 'Boxscore', 'Boxscore URL', 'Tm', 'At', 'Opp', 'W/L', 'R', 'RA', 'Inn',
        'W-L', 'Rank', 'GB', 'Win', 'Loss', 'Save', 'Time', 'D/N', 'Attendance',
        'cLI', 'Streak', 'Orig. Scheduled', 'Season', 'Num_Batters'
    ]
    print("🚀 Starting main table scraping...")
    for team in mlb_team_map:
        for season in seasons:
            url = f"https://www.baseball-reference.com/teams/{team}/{season}-schedule-scores.shtml"
            print(f"📊 Scraping {team} {season} schedule...")
            driver = get_driver()
            driver.set_page_load_timeout(10)
            if not load_url_with_retry(driver, url):
                print(f"❌ Failed to load {team} {season} page")
                safe_quit_driver(driver)
                continue
            if not wait_for_table(driver):
                print(f"❌ No table found for {team} {season}")
                safe_quit_driver(driver)
                continue
            time.sleep(1)
            _, rows = extract_table_data(driver)
            for row in rows:
                full_row = row + [season, 0]  # Add 0 as placeholder for Num_Batters
                if len(full_row) == len(final_headers):
                    all_entries.append(full_row)
            print(f"✅ Scraped {len(rows)} games from {team} {season}")
            safe_quit_driver(driver)
        time.sleep(0.1)  # Small delay to let Windows clean up
    if all_entries:
        print(f"🎯 Total games found: {len(all_entries)}")
        setupGameLogs(all_entries, final_headers)
    else:
        print("⚠️ No games found to process")


def setupGameLogs(all_entries, final_headers):
    enhanced_entries = []
    max_batters = 0
    max_pitchers = 0
    batter_headers_ref = []
    pitcher_headers_ref = []
    other_info_keys = ['umpire_HP', 'umpire_1B', 'umpire_2B', 'umpire_3B', 'umpire_LF', 'umpire_RF',
                       'time_of_game', 'attendance', 'field_condition', 'weather_temp', 'weather_wind', 'weather_sky', 'weather_precip']

    print("🏟️ Starting boxscore scraping...")
    total_entries = len(all_entries)

    # First pass: collect all batter and pitcher stats, track max counts and headers
    all_batters = []
    all_pitchers = []
    all_other_info = []
    for i, entry in enumerate(all_entries, 1):
        url = entry[3]
        abbr_team = entry[4]
        team = mlb_team_map.get(abbr_team, '').replace(" ", "")

        print(f"📋 Processing game {i}/{total_entries} - {abbr_team}")

        boxscore_loaded = False
        other_info = {k: '' for k in other_info_keys}
        for attempt in range(3):  # Try up to 3 times
            driver = get_driver()
            driver.set_page_load_timeout(5)
            if load_url_with_retry(driver, url):
                try:
                    WebDriverWait(driver, 4).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, f"table[id*='{team}batting']"))
                    )
                    time.sleep(0.5)
                    bat_headers, bat_stats = get_batter_table(driver, team)
                    pit_headers, pit_stats = get_pitcher_table(driver, team)
                    other_info = get_other_info(driver)
                    if len(bat_stats) > max_batters:
                        max_batters = len(bat_stats)
                        batter_headers_ref = bat_headers
                    if len(pit_stats) > max_pitchers:
                        max_pitchers = len(pit_stats)
                        pitcher_headers_ref = pit_headers
                    all_batters.append(bat_stats)
                    all_pitchers.append(pit_stats)
                    all_other_info.append(other_info)
                    boxscore_loaded = True
                    safe_quit_driver(driver)
                    break
                except Exception as e:
                    print(f"   ❌ Error processing boxscore: {str(e)[:50]}...")
                    safe_quit_driver(driver)
            else:
                print(f"   ❌ Failed to load boxscore (attempt {attempt+1}/3)")
                safe_quit_driver(driver)
                time.sleep(1)
        if not boxscore_loaded:
            all_batters.append([])
            all_pitchers.append([])
            all_other_info.append(other_info)
            enhanced_entries.append(entry + [''] * (len(final_headers) - len(entry)))
            continue
        time.sleep(0.1)

    # Build dynamic headers
    final_enhanced_headers = final_headers.copy()
    final_enhanced_headers.extend(other_info_keys)
    for i in range(1, max_batters + 1):
        for h in batter_headers_ref:
            final_enhanced_headers.append(f"batter_{i}_{h}")
    for i in range(1, max_pitchers + 1):
        for h in pitcher_headers_ref:
            final_enhanced_headers.append(f"pitcher_{i}_{h}")

    # Build enhanced entries
    for idx, entry in enumerate(all_entries):
        row = entry.copy()
        # Add other info
        for k in other_info_keys:
            row.append(all_other_info[idx][k])
        # Add batters
        batters = all_batters[idx]
        for batter in batters:
            row.extend(batter)
        # Pad missing batters
        for _ in range(max_batters - len(batters)):
            row.extend([''] * len(batter_headers_ref))
        # Add pitchers
        pitchers = all_pitchers[idx]
        for pitcher in pitchers:
            row.extend(pitcher)
        # Pad missing pitchers
        for _ in range(max_pitchers - len(pitchers)):
            row.extend([''] * len(pitcher_headers_ref))
        enhanced_entries.append(row)

    df = pd.DataFrame(enhanced_entries, columns=final_enhanced_headers)
    df.to_csv("./boxstats/5-10.csv", index=False)
    print(f"🎉 Successfully saved {len(df)} games to ./boxstats/final_team_logs.csv")
    print(f"🏏 Max batters found in any game: {max_batters}")
    print(f"⚾ Max pitchers found in any game: {max_pitchers}")


def get_batter_table(driver, team):
    """Extracts batter stats for the given team from the boxscore page."""
    try:
        batting_table = driver.find_element(By.CSS_SELECTOR, f"table[id*='{team}batting']")
        # Get headers
        thead = batting_table.find_element(By.TAG_NAME, "thead")
        header_elems = thead.find_elements(By.TAG_NAME, "th")
        batter_headers = [h.text.strip() for h in header_elems if h.text.strip()]
        # Remove empty or duplicate headers
        batter_headers = [h for i, h in enumerate(batter_headers) if h and (i == 0 or h != batter_headers[i-1])]
        # Get rows
        rows = batting_table.find_element(By.TAG_NAME, "tbody").find_elements(By.TAG_NAME, "tr")
        batter_stats = []
        for row in rows:
            if 'sum' in row.get_attribute('class') or 'total' in row.get_attribute('class'):
                continue
            cells = row.find_elements(By.TAG_NAME, "td")
            if len(cells) >= len(batter_headers)-1:  # -1 because name is in th
                try:
                    name_cell = row.find_element(By.TAG_NAME, "th")
                    batter_name = name_cell.text.strip()
                    # If pitcher, only include if AB > 0
                    if batter_name.endswith(" P"):
                        ab = cells[0].text.strip()
                        if ab in ('', '0', '0.0'):
                            continue
                except:
                    batter_name = ''
                batter_stats.append([batter_name] + [cell.text.strip() for cell in cells[:len(batter_headers)-1]])
        return batter_headers, batter_stats
    except Exception as e:
        return [], []

def get_pitcher_table(driver, team):
    """Extracts pitcher stats for the given team from the boxscore page."""
    try:
        pitching_table = driver.find_element(By.CSS_SELECTOR, f"table[id*='{team}pitching']")
        # Get headers
        thead = pitching_table.find_element(By.TAG_NAME, "thead")
        header_elems = thead.find_elements(By.TAG_NAME, "th")
        pitcher_headers = [h.text.strip() for h in header_elems if h.text.strip()]
        pitcher_headers = [h for i, h in enumerate(pitcher_headers) if h and (i == 0 or h != pitcher_headers[i-1])]
        # Get rows
        rows = pitching_table.find_element(By.TAG_NAME, "tbody").find_elements(By.TAG_NAME, "tr")
        pitcher_stats = []
        for row in rows:
            if 'sum' in row.get_attribute('class') or 'total' in row.get_attribute('class'):
                continue
            cells = row.find_elements(By.TAG_NAME, "td")
            if len(cells) >= len(pitcher_headers)-1:  # -1 because name is in th
                try:
                    name_cell = row.find_element(By.TAG_NAME, "th")
                    pitcher_name = name_cell.text.strip()
                except:
                    pitcher_name = ''
                pitcher_stats.append([pitcher_name] + [cell.text.strip() for cell in cells[:len(pitcher_headers)-1]])
        return pitcher_headers, pitcher_stats
    except Exception as e:
        return [], []


def get_other_info(driver):
    """Extracts umpire, time, attendance, field condition, and weather info from the boxscore page."""
    info = {
        'umpire_HP': '', 'umpire_1B': '', 'umpire_2B': '', 'umpire_3B': '', 'umpire_LF': '', 'umpire_RF': '',
        'time_of_game': '', 'attendance': '', 'field_condition': '',
        'weather_temp': '', 'weather_wind': '', 'weather_sky': '', 'weather_precip': ''
    }
    try:
        # Find the div containing "Umpires"
        divs = driver.find_elements(By.CSS_SELECTOR, "div.section_content")
        for div in divs:
            text = div.text
            if "Umpires:" in text:
                # Umpires
                umpires_match = re.search(r"Umpires: (.+?)\.\s", text)
                if umpires_match:
                    umpires_str = umpires_match.group(1)
                    for part in umpires_str.split(','):
                        part = part.strip()
                        if 'HP' in part:
                            info['umpire_HP'] = part.split('-')[-1].strip()
                        elif '1B' in part:
                            info['umpire_1B'] = part.split('-')[-1].strip()
                        elif '2B' in part:
                            info['umpire_2B'] = part.split('-')[-1].strip()
                        elif '3B' in part:
                            info['umpire_3B'] = part.split('-')[-1].strip()
                        elif 'LF' in part:
                            info['umpire_LF'] = part.split('-')[-1].strip()
                        elif 'RF' in part:
                            info['umpire_RF'] = part.split('-')[-1].strip()
                # Time of Game
                time_match = re.search(r"Time of Game: ([^\.]+)", text)
                if time_match:
                    info['time_of_game'] = time_match.group(1).strip()
                # Attendance
                att_match = re.search(r"Attendance: ([^\.]+)", text)
                if att_match:
                    info['attendance'] = att_match.group(1).strip()
                # Field Condition
                field_match = re.search(r"Field Condition: ([^\.]+)", text)
                if field_match:
                    info['field_condition'] = field_match.group(1).strip()
                # Weather
                weather_match = re.search(r"Start Time Weather: ([^\.]+)", text)
                if weather_match:
                    weather_str = weather_match.group(1)
                    # Example: 37° F, Wind 10mph out to Rightfield, Cloudy, No Precipitation
                    temp_match = re.search(r"(\d+° F)", weather_str)
                    wind_match = re.search(r"Wind ([^,]+)", weather_str)
                    sky_match = re.search(r", ([A-Za-z ]+),", weather_str)
                    precip_match = re.search(r", ([^,]+Precipitation)", weather_str)
                    if temp_match:
                        info['weather_temp'] = temp_match.group(1)
                    if wind_match:
                        info['weather_wind'] = wind_match.group(1)
                    if sky_match:
                        info['weather_sky'] = sky_match.group(1).strip()
                    if precip_match:
                        info['weather_precip'] = precip_match.group(1).strip()
                break
    except Exception as e:
        pass
    return info


scrape_maintable()
