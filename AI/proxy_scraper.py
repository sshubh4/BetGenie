import random
import undetected_chromedriver as uc
from selenium.webdriver.common.proxy import Proxy, ProxyType
import requests
import time

class ProxyManager:
    def __init__(self):
        # Example proxy list - you'd get these from a proxy service
        self.proxy_list = [
            "123.45.67.89:8080",
            "98.76.54.32:3128", 
            "11.22.33.44:8888",
            # Add more proxies here
        ]
        self.current_proxy_index = 0
    
    def get_next_proxy(self):
        """Get next proxy in rotation"""
        proxy = self.proxy_list[self.current_proxy_index]
        self.current_proxy_index = (self.current_proxy_index + 1) % len(self.proxy_list)
        return proxy
    
    def test_proxy(self, proxy_ip):
        """Test if proxy is working"""
        try:
            response = requests.get(
                "http://httpbin.org/ip", 
                proxies={"http": f"http://{proxy_ip}", "https": f"https://{proxy_ip}"}, 
                timeout=10
            )
            return response.status_code == 200
        except:
            return False

def create_driver_with_proxy(proxy_ip=None):
    """Create Chrome driver with proxy"""
    options = uc.ChromeOptions()
    
    if proxy_ip:
        options.add_argument(f'--proxy-server=http://{proxy_ip}')
        print(f"🌐 Using proxy: {proxy_ip}")
    
    # Standard options
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-extensions")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--log-level=3")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
    
    try:
        driver = uc.Chrome(options=options)
        driver.set_page_load_timeout(30)
        driver.implicitly_wait(10)
        return driver
    except Exception as e:
        print(f"❌ Failed to create driver with proxy {proxy_ip}: {e}")
        return None

class ProxyRotatingScraper:
    def __init__(self, proxy_list=None):
        self.proxy_manager = ProxyManager()
        if proxy_list:
            self.proxy_manager.proxy_list = proxy_list
        self.driver = None
        self.current_proxy = None
        self.failed_requests = 0
        self.max_failures = 3
    
    def get_working_driver(self):
        """Get a driver with a working proxy"""
        for attempt in range(len(self.proxy_manager.proxy_list)):
            proxy = self.proxy_manager.get_next_proxy()
            
            # Test proxy first
            if not self.proxy_manager.test_proxy(proxy):
                print(f"⚠️ Proxy {proxy} failed test, trying next...")
                continue
            
            # Create driver with proxy
            driver = create_driver_with_proxy(proxy)
            if driver:
                self.driver = driver
                self.current_proxy = proxy
                self.failed_requests = 0
                return driver
        
        # If all proxies fail, try without proxy
        print("🔄 All proxies failed, trying without proxy...")
        driver = create_driver_with_proxy()
        if driver:
            self.driver = driver
            self.current_proxy = None
            return driver
        
        return None
    
    def scrape_with_retry(self, url, max_retries=3):
        """Scrape URL with automatic proxy rotation on failure"""
        for attempt in range(max_retries):
            try:
                if not self.driver:
                    self.driver = self.get_working_driver()
                    if not self.driver:
                        print("❌ Could not get working driver")
                        return None
                
                print(f"🌐 Scraping {url} (attempt {attempt + 1}/{max_retries})")
                self.driver.get(url)
                time.sleep(2)
                
                # Check if page loaded successfully
                if "baseball-reference.com" in self.driver.current_url:
                    self.failed_requests = 0
                    return self.driver
                else:
                    raise Exception("Page did not load correctly")
                    
            except Exception as e:
                print(f"⚠️ Request failed: {e}")
                self.failed_requests += 1
                
                # If too many failures with current proxy, rotate
                if self.failed_requests >= self.max_failures:
                    print(f"🔄 Too many failures with current proxy, rotating...")
                    if self.driver:
                        self.driver.quit()
                        self.driver = None
                    
                    # Get new driver with different proxy
                    self.driver = self.get_working_driver()
                    if not self.driver:
                        print("❌ No working proxies available")
                        return None
                
                if attempt < max_retries - 1:
                    time.sleep(5)  # Wait before retry
        
        return None
    
    def close(self):
        """Clean up driver"""
        if self.driver:
            self.driver.quit()

# Example usage
def scrape_with_proxies():
    # You would get these from a proxy service like:
    # - ProxyMesh, Bright Data, Smartproxy, etc.
    proxy_list = [
        "proxy1.example.com:8080",
        "proxy2.example.com:8080", 
        "proxy3.example.com:8080"
    ]
    
    scraper = ProxyRotatingScraper(proxy_list)
    
    try:
        # Scrape team schedule
        url = "https://www.baseball-reference.com/teams/CHW/2021-schedule-scores.shtml"
        driver = scraper.scrape_with_retry(url)
        
        if driver:
            # Extract data here
            print("✅ Successfully loaded page")
            # Your scraping logic here...
        else:
            print("❌ Failed to load page after all retries")
            
    finally:
        scraper.close()

if __name__ == "__main__":
    scrape_with_proxies() 