






"https://baseballsavant.mlb.com/leaderboard/statcast-park-factors?type=year&year=2021&batSide=&stat=index_wOBA&condition=All&rolling=1&parks=mlb"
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
            EC.presence_of_element_located((By.TAG_NAME, "table"))
        )
        print("[DEBUG] Table found.")
        return True
    except Exception as e:
        print(f"[ERROR] Table did not appear within {timeout} seconds: {e}")
        return False

# -------- Extract Table Data --------
def extract_table_data(driver):
    try:
        tables = driver.find_elements(By.TAG_NAME, "table")  # Only print first 500 chars
         
        table = tables[15]
        # Extract headers
        header_thead = table.find_element(By.TAG_NAME, "thead")
        header_elems = header_thead.find_elements(By.TAG_NAME, "th")
        headers = [h.text.strip() for h in header_elems if h.text.strip()]
        if headers and headers[0] == "Rk.":
            headers = headers[1:]
        print(f"[DEBUG] Headers: {headers}")
        print(f"")
        # Extract data rows
        body = table.find_element(By.TAG_NAME, "tbody")
        row_elems = body.find_elements(By.TAG_NAME, "tr")

        rows = []
        for row in row_elems:
            cols = row.find_elements(By.TAG_NAME, "span")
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
def scrape(season):
    url = (
        f"https://baseballsavant.mlb.com/leaderboard/statcast-park-factors?type=year&year={season}&batSide=&stat=index_wOBA&condition=All&rolling=1&parks=mlb"
    )

    print(f"[DEBUG] Scrapping park factors from {season}")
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
            df.to_csv(f"./parkfactors/parkfactors_{season}.csv", index=False)
            print(f"✅ Saved parkfactors_{season}.csv")
        except Exception as e:
            print(f"[ERROR] Could not save CSV: {e}")
    safe_quit_driver(driver)
# -------- Seasons Configuration --------


seasons = [2021,2022,2023,2024,2025]
for season in seasons:
    scrape(season)