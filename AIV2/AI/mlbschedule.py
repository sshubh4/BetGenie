import requests
from bs4 import BeautifulSoup
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
import time

# --- CONFIG ---

seasons = [2025]
chrome_driver_path = r"C:\Users\Owner\Documents\chromedriver.exe"  # Update if needed

# --- SETUP SELENIUM ---

chrome_options = Options()
chrome_options.add_argument("--headless")
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--log-level=3")
driver = webdriver.Chrome(service=Service(chrome_driver_path), options=chrome_options)


def click_button_and_get_html(url):
    driver.get(url)
    time.sleep(3)

    # Example: click a button by visible text (adjust if needed)
    try:
        # Replace this selector with whatever button you need
        button = driver.find_element(By.XPATH, '//button[contains(text(), "Show More")]')
        button.click()
        print("✅ Button clicked.")
        time.sleep(2)
    except Exception as e:
        print("⚠️ Button not found or couldn't be clicked:", e)

    # Return page HTML after interaction
    return driver.page_source


def scrape(season):
    all_data = []
    headers = []
    url = f"https://www.fangraphs.com/roster-resource/injury-report?groupby=all&timeframe=current&season={season}"

    # Use Selenium to click button, get HTML, then parse with BS4
    page_html = click_button_and_get_html(url)
    html_soup = BeautifulSoup(page_html, "html.parser")

    tables = html_soup.find_all("table")
    if not tables:
        print("No tables found on the page.")
        return

    if len(tables) <= 9:
        print("Table 9 does not exist.")
        return

    table = tables[9]  # Get the 10th table

    if not headers:
        header_elems = table.find_all("th")
        headers = [h.get_text(strip=True) for h in header_elems]

    rows = table.find_all("tr")[1:]  # Skip header
    for row in rows:
        cols = [col.get_text(strip=True) for col in row.find_all("td")]
        if cols:
            all_data.append(cols)

    df = pd.DataFrame(all_data, columns=headers)
    df.to_csv(f"injury_report_{season}.csv", index=False)
    print(f"✅ Saved injury report for {season}")


# Run it
for s in seasons:
    scrape(s)

driver.quit()