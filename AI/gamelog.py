from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
import pandas as pd
import time
from datetime import datetime
import undetected_chromedriver as uc
import threading

print("Script started")

# -------- Safe Driver Quit Function --------
def safe_quit_driver(driver, timeout=5):
    def quit_driver():
        try:
            driver.quit()
        except:
            pass
    thread = threading.Thread(target=quit_driver)
    thread.daemon = True
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        print("[WARNING] Driver quit timed out, forcing cleanup...")
        try:
            driver.close()
        except:
            pass

# -------- Chrome Driver Setup --------
def get_driver():
    options = uc.ChromeOptions()
    options.add_argument("--disable-gpu")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--log-level=3")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
    print("[DEBUG] Using undetected-chromedriver")
    driver = uc.Chrome(options=options)
    print("[DEBUG] Chrome driver started successfully.")
    return driver

# -------- Retry Logic for driver.get() --------
def load_url_with_retry(driver, url, retries=3):
    for attempt in range(retries):
        try:
            print(f"[DEBUG] Attempting to load URL: {url}")
            driver.get(url)
            print("[DEBUG] Page loaded successfully.")
            return True
        except TimeoutException:
            print(f"⏱ Timeout loading {url}. Retrying ({attempt+1}/{retries})...")
            time.sleep(3)
        except WebDriverException as e:
            print(f"❌ WebDriver error: {e}")
            return False
    print(f"[ERROR] Failed to load URL after {retries} attempts.")
    return False

# -------- Wait for Table --------
def wait_for_table(driver, timeout=20):
    print("[DEBUG] Waiting for table to appear...")
    try:
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.ID, "daily"))
        )
        print("[DEBUG] Table found.")
        return True
    except Exception as e:
        print(f"[ERROR] Table did not appear within {timeout} seconds: {e}")
        return False

# -------- Extract Table Data --------
def extract_table_data(driver):
    try:
        table = driver.find_element(By.ID, "daily")
        print("📊 Found table with class 'daily'.")
        # Extract headers
        header_thead = table.find_element(By.TAG_NAME, "thead")
        header_elems = header_thead.find_elements(By.TAG_NAME, "th")
        headers = [h.text.strip() for h in header_elems if h.text.strip()]
        print(f"[DEBUG] Headers: {headers}")
        print(f"")
        # Extract data rows
        body = table.find_element(By.TAG_NAME, "tbody")
        row_elems = body.find_elements(By.TAG_NAME, "tr")

        rows = []
        for row in row_elems:
            cols = row.find_elements(By.TAG_NAME, "td")
            cell_texts = [td.text.strip() for td in cols]
            if any(cell_texts):  # Make sure row has at least one non-empty cell
                rows.append(cell_texts)

        print(f"[DEBUG] Found {len(rows)} data rows.")
        if rows:
            return headers, rows
        else:
            return [], []
    except Exception as e:
        print(f"[ERROR] Exception while extracting table data: {e}")
        return [], []

# -------- Main Scrape Function --------
def scrape_bat():
    start_date = datetime.strptime("2021-04-01", "%Y-%m-%d")
    today = datetime.today()
    lastndays = (today - start_date).days
    today_str = today.strftime("%Y-%m-%d")

    url = (
        f"https://www.baseball-reference.com/leagues/daily.fcgi"
        f"?request=1&type=b&dates=lastndays&lastndays={lastndays}"
        f"&since=2021-04-01&fromandto={today_str}.{today_str}"
        f"&level=mlb&franch=ANY"
    )

    print(f"[DEBUG] Scraping full batting data from 2021-04-01 to {today_str}...")
    driver = get_driver()
    driver.set_page_load_timeout(20)
    if not load_url_with_retry(driver, url):
        print("❌ Failed to load page.")
        safe_quit_driver(driver)
        return
    if not wait_for_table(driver, timeout=30):
        print("❌ Table did not load. Exiting.")
        safe_quit_driver(driver)
        return
    time.sleep(5)
    headers, rows = extract_table_data(driver)
    if not headers or not rows:
        print("⚠️ No data extracted.")
    else:
        try:
            df = pd.DataFrame(rows, columns=headers)
            df.to_csv(f"batting_stats_2021_to_today.csv", index=False)
            print(f"✅ Saved batting_stats_2021_to_today.csv")
        except Exception as e:
            print(f"[ERROR] Could not save CSV: {e}")
    safe_quit_driver(driver)


# -------- Main Scrape Function --------
def scrape_pitch():
    start_date = datetime.strptime("2021-04-01", "%Y-%m-%d")
    today = datetime.today()
    lastndays = (today - start_date).days
    today_str = today.strftime("%Y-%m-%d")

    url = (
        f"https://www.baseball-reference.com/leagues/daily.fcgi"
        f"?request=1&type=p&dates=lastndays&lastndays={lastndays}"
        f"&since=2021-04-01&fromandto={today_str}.{today_str}"
        f"&level=mlb&franch=ANY"
    )

    print(f"[DEBUG] Scraping full batting data from 2021-04-01 to {today_str}...")
    driver = get_driver()
    driver.set_page_load_timeout(20)
    if not load_url_with_retry(driver, url):
        print("❌ Failed to load page.")
        safe_quit_driver(driver)
        return
    if not wait_for_table(driver, timeout=30):
        print("❌ Table did not load. Exiting.")
        safe_quit_driver(driver)
        return
    time.sleep(5)
    headers, rows = extract_table_data(driver)
    if not headers or not rows:
        print("⚠️ No data extracted.")
    else:
        try:
            df = pd.DataFrame(rows, columns=headers)
            df.to_csv(f"pitching_stats_2021_to_today.csv", index=False)
            print(f"✅ Saved pitching_stats_2021_to_today.csv")
        except Exception as e:
            print(f"[ERROR] Could not save CSV: {e}")
    safe_quit_driver(driver)
# -------- Seasons Configuration --------
seasons = {
    2021: {"start": "April 1", "end": "October 3"},
    2022: {"start": "April 7", "end": "October 5"},
    2023: {"start": "March 30", "end": "October 1"},
    2024: {"start": "March 28", "end": "September 30"},
    2025: {"start": "March 18", "end": "September 28"},
}

today = datetime.today()

# -------- Format Seasons & Start Scraping --------
for year, dates in seasons.items():
    start_date = datetime.strptime(f"{dates['start']} {year}", "%B %d %Y")
    end_date = datetime.strptime(f"{dates['end']} {year}", "%B %d %Y")

    formatted_season = {
        "start": start_date.strftime("%Y-%m-%d"),
        "end": end_date.strftime("%Y-%m-%d"),
        "label": str(year)
    }

scrape_bat()
scrape_pitch()