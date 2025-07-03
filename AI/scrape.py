import csv
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

chrome_options = Options()
chrome_options.add_argument("--headless")  # Enable headless mode
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--ignore-certificate-errors")
chrome_options.add_argument("--log-level=3")
chrome_options.add_argument(
    "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
)
chrome_options.add_argument("--disable-web-security")
chrome_options.add_argument("--allow-running-insecure-content")

service = Service(r"C:\Users\jorda\Documents\Projects\chromedriver.exe")
driver = webdriver.Firefox(options=chrome_options)

# mapping of our categories to FanGraphs 'stats' query param
CATEGORIES = {
    "batting": "bat",
    "pitching": "pit",
    "fielding": "fld"  # if 'fld' doesn’t work, check the URL params on FG for fielding
}

SEASONS = [2021, 2022, 2023, 2024, 2025]

def scrape_fg_team_leaderboard(season, cat_code, season_start=2021, season_end=2025):
    """
    season: int, one year (e.g. 2024)
    cat_code: "bat", "pit", or "fld"
    Writes out <cat>_<season>.csv
    """
    url = (
        "https://www.fangraphs.com/leaders.aspx"
        f"?pos=all&stats={cat_code}&lg=all&qual=0&type=0"
        f"&season={season}&month=0&season1={season_start}"
        f"&ind=0&team=0&rost=0&age=0&filter="
        f"&startdate={season_start}-03-30&enddate={season_end}-10-01"
        "&sort=17,d"
    )
    driver.get(url)
    time.sleep(2)  # let the table render
    
    # FanGraphs uses an ID like "LeaderBoard1_dg1_ctl00" on the main table
    table = driver.find_element(By.ID, "LeaderBoard1_dg1_ctl00")
    
    # headers
    th_elems = table.find_elements(By.TAG_NAME, "th")
    header_elems = [th for th in header_elems if th.get_attribute("class") == "col"]
    headers = [h.text for h in header_elems]
    print(headers)
    # data rows
    rows = table.find_element(By.TAG_NAME, "tbody") \
                        .find_elements(By.TAG_NAME, "tr")
    data = []
    for row in rows:
        cols = row.find_elements(By.TAG_NAME, "td")
        data.append([c.text for c in cols])
    
    # write CSV
    fname = f"{cat_code}_{season}.csv"
    with open(fname, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(data)
    print(f"✓ {len(data)} rows → {fname}")

if __name__ == "__main__":
    # set up Chrome driver
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service)
    
    try:
        for season in SEASONS:
            for name, code in CATEGORIES.items():
                print(f"Scraping {name} for {season}…")
                scrape_fg_team_leaderboard(season, code)
    finally:
        driver.quit()
