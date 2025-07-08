from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import pandas as pd
from selenium.webdriver.common.action_chains import ActionChains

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
chrome_options.add_argument("--allow-running-insecure-content")

service = Service(r"C:\Users\jorda\Documents\Projects\chromedriver.exe")
driver = webdriver.Chrome(service=service, options=chrome_options)

# Open URL
url = "https://www.oddsshark.com/nba/odds"
driver.get(url)

# Wait for the 'Total' button and click it
total_button = WebDriverWait(driver, 10).until(
    EC.element_to_be_clickable((By.CSS_SELECTOR, "button[data-key='total']"))
)
ActionChains(driver).click(total_button).perform()


games_data=[]
boxes = driver.find_elements(By.CLASS_NAME, "odds--group__events-container.basketball")[0]
teams = boxes.find_elements(By.CLASS_NAME, "participant-name")
for i in range(0,len(teams),2):
    away = teams[i].text.strip()
    home = teams[i + 1].text.strip()
    if 'LA' in home:
        home = home.replace('LA', '').strip()
    if 'LA' in away:
        away = away.replace('LA', '').strip()
    games_data.append({
        "away_team": away,
        "home_team": home,
        "over": None,  # Placeholder for later
        "under": None  # Placeholder for later
    })
# Step 3: Extract Over/Under information and add it to the respective game
totals = boxes.find_elements(By.CSS_SELECTOR, ".best-odds .odds-total > div:first-child")  # Locate all total odds elements
counter = 0
for game in games_data:
    game["over"] = totals[counter].text.strip()
    counter+=1
    game["under"] = totals[counter].text.strip()
    counter+=1
# Locate all games
for game in games_data:
    print(game)


driver.quit()

df = pd.DataFrame(games_data)
df.to_csv("todays_schedule.csv" ,index=False)
