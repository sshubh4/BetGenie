// Test script to verify backend endpoints
const BASE_URL = 'http://localhost:8080';

const testEndpoints = async () => {
  const endpoints = [
    '/health',
    '/aipicks',
    '/safepicks', 
    '/discrepancies',
    '/yourbets'
  ];

  console.log('🧪 Testing BetGenie Backend Endpoints...\n');

  for (const endpoint of endpoints) {
    try {
      console.log(`Testing ${endpoint}...`);
      const response = await fetch(`${BASE_URL}${endpoint}`);
      
      if (response.ok) {
        const data = await response.json();
        console.log(`✅ ${endpoint}: ${response.status} - ${Array.isArray(data) ? data.length : 'OK'} items`);
      } else {
        console.log(`⚠️  ${endpoint}: ${response.status} - ${response.statusText}`);
      }
    } catch (error) {
      console.log(`❌ ${endpoint}: Connection failed - ${error.message}`);
    }
  }

  console.log('\n📝 Instructions:');
  console.log('1. Make sure your Go backend is running: cd BetGenie/backend && go run cmd/api/main.go');
  console.log('2. If you see connection errors, check that the backend is accessible at http://localhost:8080');
  console.log('3. Empty arrays are normal - endpoints are working but no data has been populated yet');
};

// Run the test
testEndpoints(); 