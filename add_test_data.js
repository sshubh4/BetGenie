// Simple script to add test data
const testPicks = [
  {
    sport: "NBA",
    matchup: "Lakers vs Warriors",
    pick: "Lakers to win",
    confidence: 85,
    odds: "+150",
    date: "2024-12-27"
  },
  {
    sport: "NFL", 
    matchup: "Chiefs vs Bills",
    pick: "Chiefs -3.5",
    confidence: 92,
    odds: "-110",
    date: "2024-12-27"
  },
  {
    sport: "MLB",
    matchup: "Yankees vs Red Sox", 
    pick: "Over 8.5 runs",
    confidence: 78,
    odds: "+120",
    date: "2024-12-27"
  }
];

async function addTestData() {
  console.log('Adding test data...');
  
  for (const pick of testPicks) {
    try {
      const response = await fetch('http://localhost:8080/aipicks', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(pick)
      });
      
      if (response.ok) {
        console.log(`✅ Added: ${pick.matchup}`);
      } else {
        console.log(`❌ Failed: ${pick.matchup} - ${response.status}`);
      }
    } catch (error) {
      console.log(`❌ Error: ${error.message}`);
    }
  }
  
  // Get all picks
  try {
    const response = await fetch('http://localhost:8080/aipicks');
    const data = await response.json();
    console.log('\n📊 Current database data:');
    console.log(JSON.stringify(data, null, 2));
  } catch (error) {
    console.log('❌ Error getting data:', error.message);
  }
}

if (typeof window === 'undefined') {
  // Node.js environment
  const fetch = require('node-fetch');
  addTestData();
} else {
  // Browser environment - expose function globally
  window.addTestData = addTestData;
} 