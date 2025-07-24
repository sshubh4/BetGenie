import pandas as pd
import numpy as np
import os
import sys
import time
import undetected_chromedriver as uc
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options

def get_driver():
    options = uc.ChromeOptions()
    options.add_argument("--disable-gpu")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--log-level=3")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64)")  # Ensure headless mode for server/EC2
    options.add_argument("--no-sandbox")  # Performance for cloud
    options.add_argument("--disable-dev-shm-usage")  # Performance for cloud
    options.add_argument("--enable-unsafe-swiftshader")  # Silence WebGL warning
    # Use the local ChromeDriver binary in Documents/Projects
    driver = uc.Chrome(options=options, driver_executable_path=r"C:\Users\Owner\Documents\Projects\chromedriver.exe")
    return driver
time.start()
df = pd.read_csv("./boxstats/final_team_logs.csv")

# find gamelogs without boxscore data
for index, row in df.iterrows():
    if row['batter_1'] == '':
        #rescrape the boxscore
        url =  row['Boxscore URL']
        driver = get_driver()
        driver.get(url)
        
        time.sleep(10)

        driver.quit()

time.end()
print(time.time() - start_time)