from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException, NoSuchElementException
import pandas as pd
import time
import undetected_chromedriver as uc
import threading

print("Script started")

# -------- Safe Driver Quit Function --------
def safe_quit_driver(driver, timeout=5):
    """Safely quit driver with timeout to prevent hanging"""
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
    # options.add_argument("--headless")  # Uncomment to run in background
    options.add_argument("--disable-gpu")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--log-level=3")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36"
    )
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
    print("[DEBUG] Waiting for at least one table to be present and visible...")
    try:
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.TAG_NAME, "table"))
        )
        print("[DEBUG] Table(s) found on page.")
        return True
    except Exception as e:
        print(f"[ERROR] Table did not appear within {timeout} seconds: {e}")
        return False

# -------- Set Show Entries to "All" --------
def set_show_all_entries(driver):
    try:
        select_elem = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.TAG_NAME, "select"))
        )
        select = Select(select_elem)
        print("[DEBUG] Available dropdown options:")
        for opt in select.options:
            print(" -", opt.text)

        last_option = select.options[-1]
        select.select_by_visible_text(last_option.text)
        print(f"✅ Selected dropdown option: {last_option.text}")
        time.sleep(8)  # Increased wait time for table to load
    except Exception as e:
        print(f"[ERROR] Could not set dropdown to all entries: {e}")

# -------- Extract Table from Page --------
def extract_table_data(driver):
    try:
        tables = driver.find_elements(By.TAG_NAME, "table")
        print(f"📊 Found {len(tables)} tables.")
        if not tables:
            print("❌ No tables found on the page.")
            return [], []
        
        # Try to find the injury report table more specifically
        for idx, table in enumerate(tables):
            print(f"[DEBUG] Checking table {idx + 1}/{len(tables)}")
            
            # Look for headers in th elements
            header_elems = table.find_elements(By.TAG_NAME, "th")
            headers = [h.text.strip() for h in header_elems if h.text.strip()]
            
            # If no th headers, try looking for the first row as headers
            if not headers:
                first_row = table.find_elements(By.TAG_NAME, "tr")
                if first_row:
                    header_cells = first_row[0].find_elements(By.TAG_NAME, "td")
                    headers = [h.text.strip() for h in header_cells if h.text.strip()]
            
            print(f"[DEBUG] Table {idx + 1} headers: {headers}")
            
            if headers:
                print(f"[DEBUG] Using table index {idx} with headers: {headers}")
                print("[DEBUG] Table HTML snippet:")
                print(table.get_attribute('outerHTML')[:1000])
                
                # Get all rows except header
                row_elems = table.find_elements(By.TAG_NAME, "tr")[1:]
                rows = []
                for row in row_elems:
                    cols = [td.text.strip() for td in row.find_elements(By.TAG_NAME, "td")]
                    if cols and any(cols):  # Make sure row has content
                        rows.append(cols)
                
                print(f"[DEBUG] Found {len(rows)} data rows")
                if rows:
                    return headers, rows
                else:
                    print(f"[DEBUG] Table {idx} has headers but no data rows")
        
        print("❌ No table with non-empty headers and data found.")
        return [], []
    except Exception as e:
        print(f"[ERROR] Exception while extracting table data: {e}")
        return [], []

# -------- Main Scrape Function --------
def scrape(season):
    url = f"https://www.fangraphs.com/roster-resource/injury-report?groupby=all&timeframe=current&season={season}"
    print(f"[DEBUG] Scraping season: {season}")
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
    set_show_all_entries(driver)  # 🆕 Select "All" from dropdown

    print("[DEBUG] Printing first 1000 characters of page source:")
    try:
        print(driver.page_source[:1000])
    except Exception as e:
        print(f"[ERROR] Could not print page source: {e}")

    headers, rows = extract_table_data(driver)
    if not headers or not rows:
        print("⚠️ No data extracted.")
    else:
        try:
            df = pd.DataFrame(rows, columns=headers)
            df.to_csv(f"injury_report_{season}.csv", index=False)
            print(f"✅ Saved injury_report_{season}.csv")
        except Exception as e:
            print(f"[ERROR] Could not save CSV: {e}")
    safe_quit_driver(driver)

# -------- Run the Script --------
seasons = [2025]
for s in seasons:
    scrape(s)
