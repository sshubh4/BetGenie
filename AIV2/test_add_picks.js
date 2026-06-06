const fetch = require('node-fetch');

const samplePicks = [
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

async function addSamplePicks() {
  console.log('🧪 Adding sample AI picks to database...\n');
  
  for (const pick of samplePicks) {
    try {
      const response = await fetch('http://localhost:8080/aipicks', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(pick)
      });
      
      if (response.ok) {
        const result = await response.json();
        console.log(`✅ Added ${pick.sport} pick: ${pick.matchup}`);
      } else {
        console.log(`❌ Failed to add ${pick.sport} pick: ${response.status}`);
      }
    } catch (error) {
      console.log(`❌ Error adding ${pick.sport} pick:`, error.message);
    }
  }
  
  // Test GET endpoint
  console.log('\n🔍 Testing GET endpoint...');
  try {
    const response = await fetch('http://localhost:8080/aipicks');
    const data = await response.json();
    console.log(`📊 Retrieved ${data.length} picks from database`);
    console.log('Sample data:', JSON.stringify(data[0], null, 2));
  } catch (error) {
    console.log('❌ Error getting picks:', error.message);
  }
}

addSamplePicks(); 