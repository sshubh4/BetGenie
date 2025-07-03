from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import Select
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.action_chains import ActionChains
import pandas as pd
import os
import csv
import time

# Configure ChromeDriver
chrome_options = Options()
chrome_options.add_argument("--headless")  # Enable headless mode
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--ignore-certificate-errors")
chrome_options.add_argument("--log-level=3")
chrome_options.add_argument(
    "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
)

chrome_options.add_argument("--disable-web-security")
chrome_options.add_argument("--allow-running-insecure-content")  # Allow insecure content

service = Service(r"C:\Users\jorda\Documents\Projects\chromedriver.exe")
driver = webdriver.Chrome(service=service, options=chrome_options)

# List of NBA teams with abbreviations and team IDs
nba_teams = [
    
    {"name": "Atlanta Hawks", "abbreviation": "ATL", "team_id": 1610612737},
    {"name": "Boston Celtics", "abbreviation": "BOS", "team_id": 1610612738},
    {"name": "Brooklyn Nets", "abbreviation": "BKN", "team_id": 1610612751},
    {"name": "Charlotte Hornets", "abbreviation": "CHA", "team_id": 1610612766},
    {"name": "Chicago Bulls", "abbreviation": "CHI", "team_id": 1610612741},
    {"name": "Cleveland Cavaliers", "abbreviation": "CLE", "team_id": 1610612739},
    {"name": "Dallas Mavericks", "abbreviation": "DAL", "team_id": 1610612742},
    {"name": "Denver Nuggets", "abbreviation": "DEN", "team_id": 1610612743},
    {"name": "Detroit Pistons", "abbreviation": "DET", "team_id": 1610612765},
    {"name": "Golden State Warriors", "abbreviation": "GSW", "team_id": 1610612744},
    {"name": "Houston Rockets", "abbreviation": "HOU", "team_id": 1610612745},
    {"name": "Indiana Pacers", "abbreviation": "IND", "team_id": 1610612754},
    {"name": "Los Angeles Clippers", "abbreviation": "LAC", "team_id": 1610612746},
    {"name": "Los Angeles Lakers", "abbreviation": "LAL", "team_id": 1610612747},
    {"name": "Memphis Grizzlies", "abbreviation": "MEM", "team_id": 1610612763},
    {"name": "Miami Heat", "abbreviation": "MIA", "team_id": 1610612748},
    {"name": "Milwaukee Bucks", "abbreviation": "MIL", "team_id": 1610612749},
    {"name": "Minnesota Timberwolves", "abbreviation": "MIN", "team_id": 1610612750},
    {"name": "New Orleans Pelicans", "abbreviation": "NOP", "team_id": 1610612740},
    {"name": "New York Knicks", "abbreviation": "NYK", "team_id": 1610612752},
    {"name": "Oklahoma City Thunder", "abbreviation": "OKC", "team_id": 1610612760},
    {"name": "Orlando Magic", "abbreviation": "ORL", "team_id": 1610612753},
    {"name": "Philadelphia 76ers", "abbreviation": "PHI", "team_id": 1610612755},
    {"name": "Phoenix Suns", "abbreviation": "PHX", "team_id": 1610612756},
    {"name": "Portland Trail Blazers", "abbreviation": "POR", "team_id": 1610612757},
    {"name": "Sacramento Kings", "abbreviation": "SAC", "team_id": 1610612758},
    {"name": "San Antonio Spurs", "abbreviation": "SAS", "team_id": 1610612759},
    {"name": "Toronto Raptors", "abbreviation": "TOR", "team_id": 1610612761},
    {"name": "Utah Jazz", "abbreviation": "UTA", "team_id": 1610612762},
    {"name": "Washington Wizards", "abbreviation": "WAS", "team_id": 1610612764}
]

seasons = [f"{year}-{str(year + 1)[-2:]}" for year in range(2019, 2025)]

def scrape_team_data(team, season):
    """Scrape data for a specific team and season."""
    all_data = []
    headers = []

    url = f"https://www.nba.com/stats/team/{team['team_id']}/boxscores?Season={season}"
    print(f"Fetching data for {team['name']} ({season}): {url}")
    try:
        driver.get(url)
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.CLASS_NAME, "Crom_base__f0niE"))
        )

        # Select "All" from dropdown
        try:
            dropdown = Select(driver.find_elements(By.CLASS_NAME, "DropDown_select__4pIg9")[2])
            dropdown.select_by_visible_text("All")
            print("Dropdown 'All' selected.")
        except Exception as e:
            print(f"Error selecting 'All' for {team['name']} ({season}): {e}")

        # Locate headers
        headers = driver.find_element(By.CLASS_NAME, "Crom_headers__mzI_m").find_elements(By.TAG_NAME, "th")
        headers = [header.text.strip() for header in headers]

        # Locate rows
        rows = driver.find_element(By.CLASS_NAME, "Crom_body__UYOcU").find_elements(By.TAG_NAME, "tr")
        for row in rows:
            cells = row.find_elements(By.TAG_NAME, "td")
            game_data = [cell.text.strip() for cell in cells]
            if not any(game_data):  # Avoid blank rows
                continue
            all_data.append(game_data)

    except Exception as e:
        print(f"Error scraping data for {team['name']} ({season}): {e}")

    return headers, all_data

# Main scraping loop
for team in nba_teams:
    output_file = f"{team['name'].replace(' ', '_')}_Game_Logs.csv"

    team_data = []
    headers = []

    for season in seasons:
        headers, season_data = scrape_team_data(team, season)
        if season_data:
            team_data.extend(season_data)

    if team_data:
        # Save data to CSV
        with open(output_file, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if headers:
                writer.writerow(headers)  # Write headers
            writer.writerows(team_data)  # Write rows of data
        print(f"Data for {team['name']} saved to {output_file}.")
    else:
        print(f"No data available for {team['name']}.")

# Close the browser
driver.quit()

