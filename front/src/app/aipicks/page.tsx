"use client";
import React, { useState, useMemo } from 'react';
import genielogo from '@/images/genielogo.png';

interface Pick {
  id: number;
  sport: string;
  title: string;
  prediction: string;
  confidence: number;
  odds: number;
  date: string; // ISO string (e.g., "2024-04-25")
}

const detailedInfoText: string = `
Straight Pick (Winner)
Example: "Manchester United to win"
This is the simplest and most common pick, often called Moneyline in the U.S.

📊 2. Point Spread / Handicap
Example: "Lakers -4.5" (Lakers must win by more than 4.5 points)
Used heavily in basketball and American football
AI predicts not just a win, but by how much

🎯 3. Over/Under (Total Points/Goals)
Example: "Over 2.5 goals" in a soccer match
AI estimates the combined score
Useful for games where winner is unclear, but high/low scoring is predictable

🎲 4. Double Chance
Example: "Win or Draw" (covers 2 of 3 outcomes)
Common in soccer; lower odds, higher safety
AI can suggest these when it's unsure about a clear win

🔢 5. Correct Score
Example: "Real Madrid 2-1 Barcelona"
Higher risk, but great for AI with historical data patterns
Usually shown with a confidence percentage

🕰 6. First Half / Second Half Picks
Example: "Juventus to lead at halftime"
AI can be trained to predict momentum and pacing within the game

⚽ 7. Player Props
Example: "Mbappe to score anytime"
Great in high-profile games with trackable players
Requires deep player-level data

💼 8. Parlay / Multi-leg Picks
Multiple predictions bundled together (higher risk/reward)
Example: "Lakers win + Over 210.5 total points"
`;

const picks: Pick[] = [
  {
    id: 1,
    sport: "Football",
    title: "Manchester United vs Chelsea",
    prediction: "Manchester United to win",
    confidence: 72,
    odds: 2.10,
    date: "2024-04-25",
  },
  {
    id: 2,
    sport: "Basketball",
    title: "Aakers vs Nets",
    prediction: "Lakers to win",
    confidence: 68,
    odds: 1.35,
    date: "2024-04-25",
  },
  {
    id: 3,
    sport: "Basketball",
    title: "Suns vs Clippers",
    prediction: "Suns to win",
    confidence: 78,
    odds: 1.35,
    date: "2024-04-25",
  },
  {
    id: 4,
    sport: "Football",
    title: "Real Madrid vs Barcelona",
    prediction: "Real Madrid to win",
    confidence: 63,
    odds: 2.50,
    date: "2024-04-26",
  },
  {
    id: 5,
    sport: "Basketball",
    title: "Heat vs Bucks",
    prediction: "Bucks to win",
    confidence: 70,
    odds: 1.75,
    date: "1900-04-26",
  },
  {
    id: 6,
    sport: "Football",
    title: "Arsenal v Tottenham",
    prediction: "Arsenal to win",
    confidence: 65,
    odds: 2.40,
    date: "2024-04-27",
  },
  {
    id: 7,
    sport: "Basketball",
    title: "76ers vs Knicks",
    prediction: "Toers to win",
    confidence: 60,
    odds: 2.20,
    date: "2024-04-27",
  },
  {
    id: 8,
    sport: "Football",
    title: "Juventus vs Napoli",
    prediction: "Draw",
    confidence: 58,
    odds: 3.50,
    date: "2000-04-27",
  },
  {
    id: 9,
    sport: "Basketball",
    title: "Warriors vs Nuggets",
    prediction: "Warriors to win",
    confidence: 88,
    odds: 1.90,
    date: "2024-04-27",
  },
];

// Dummy data for ticker
const tickerScores = [
  'Man City 2 - 1 Chelsea',
  'Lakers 102 - 88 Celtics',
  'Eagles 24 - 8 Patriots',
  '+ 10.6 OHT',
];

// Dummy team logos (replace with real ones as needed)
const teamLogos: Record<string, string> = {
  'Manchester United': 'https://upload.wikimedia.org/wikipedia/en/7/7a/Manchester_United_FC_crest.svg',
  'Chelsea': 'https://upload.wikimedia.org/wikipedia/en/c/cc/Chelsea_FC.svg',
  'Lakers': 'https://upload.wikimedia.org/wikipedia/commons/3/3c/Los_Angeles_Lakers_logo.svg',
  'Nets': 'https://upload.wikimedia.org/wikipedia/commons/4/44/Brooklyn_Nets_newlogo.svg',
  'Suns': 'https://upload.wikimedia.org/wikipedia/en/d/dc/Phoenix_Suns_logo.svg',
  'Clippers': 'https://upload.wikimedia.org/wikipedia/en/b/bb/Los_Angeles_Clippers_%282015%29.svg',
  'Real Madrid': 'https://upload.wikimedia.org/wikipedia/en/5/56/Real_Madrid_CF.svg',
  'Barcelona': 'https://upload.wikimedia.org/wikipedia/en/4/47/FC_Barcelona_%28crest%29.svg',
  'Heat': 'https://upload.wikimedia.org/wikipedia/en/f/fb/Miami_Heat_logo.svg',
  'Bucks': 'https://upload.wikimedia.org/wikipedia/en/4/4a/Milwaukee_Bucks_logo.svg',
  'Arsenal': 'https://upload.wikimedia.org/wikipedia/en/5/53/Arsenal_FC.svg',
  'Tottenham': 'https://upload.wikimedia.org/wikipedia/en/b/b4/Tottenham_Hotspur.svg',
  '76ers': 'https://upload.wikimedia.org/wikipedia/en/0/0e/Philadelphia_76ers_logo.svg',
  'Knicks': 'https://upload.wikimedia.org/wikipedia/en/2/25/New_York_Knicks_logo.svg',
  'Juventus': 'https://upload.wikimedia.org/wikipedia/commons/1/15/Juventus_FC_2017_logo.svg',
  'Napoli': 'https://upload.wikimedia.org/wikipedia/commons/2/2d/SSC_Napoli.svg',
  'Warriors': 'https://upload.wikimedia.org/wikipedia/en/0/01/Golden_State_Warriors_logo.svg',
  'Nuggets': 'https://upload.wikimedia.org/wikipedia/en/7/76/Denver_Nuggets.svg',
};

function formatDate(isoDate: string): string {
  const dateObj = new Date(isoDate);
  if (isNaN(dateObj.getTime())) {
    return isoDate;
  }
  return dateObj.toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

// Helper to extract team names from title
function getTeams(title: string) {
  const vs = title.split(/ vs | v | vs. | - /i);
  return vs.length === 2 ? vs : [title, ''];
}

const sportsTabs = [
  { label: 'NFL', icon: '🏈' },
  { label: 'Soccer', icon: '⚽' },
  { label: 'NBA', icon: '🏀' },
  { label: 'MLB', icon: '⚾' },
];

const SOCCER_BG =
  'https://images.unsplash.com/photo-1506744038136-46273834b3fb?auto=format&fit=crop&w=1200&q=80'; // Placeholder soccer bg

const AiPicks: React.FC = () => {
  const [sportTab, setSportTab] = useState('All');
  const [dateFilter, setDateFilter] = useState('');
  const [oddsMin, setOddsMin] = useState('');
  const [oddsMax, setOddsMax] = useState('');
  const [confidence, setConfidence] = useState('');

  const filteredPicks = useMemo(() => {
    let result = picks.slice();
    if (sportTab !== 'All') {
      result = result.filter((p) => p.sport.toLowerCase() === sportTab.toLowerCase());
    }
    if (dateFilter) {
      result = result.filter((p) => p.date === dateFilter);
    }
    const minVal = parseFloat(oddsMin);
    if (!isNaN(minVal)) {
      result = result.filter((p) => p.odds >= minVal);
    }
    const maxVal = parseFloat(oddsMax);
    if (!isNaN(maxVal)) {
      result = result.filter((p) => p.odds <= maxVal);
    }
    const confVal = parseFloat(confidence);
    if (!isNaN(confVal)) {
      result = result.filter((p) => p.confidence >= confVal);
    }
    return result;
  }, [sportTab, dateFilter, oddsMin, oddsMax, confidence]);

  return (
    <div className="relative min-h-screen bg-[#101624] pb-20">
      {/* Hero Section */}
      <div className="relative rounded-3xl overflow-hidden mb-8 shadow-xl min-h-[340px] flex items-center max-w-5xl mx-auto border border-[#232b3e]">
        <img
          src={SOCCER_BG}
          alt="Soccer background"
          className="absolute inset-0 w-full h-full object-cover object-center opacity-60 blur-[2px] scale-105"
          style={{ zIndex: 1 }}
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#101624cc] to-[#101624ee] z-10" />
        <div className="relative z-20 px-10 py-16 flex flex-col items-start gap-6 w-full max-w-3xl">
          <div className="flex items-center gap-3 mb-2">
            <img src={genielogo.src} alt="Bet Genie" width={48} height={48} className="rounded-full bg-[#181f32] p-1" />
            <span className="text-primary text-3xl font-extrabold tracking-tight">Bet Genie</span>
          </div>
          <h1 className="text-5xl md:text-6xl font-extrabold text-white leading-tight mb-2" style={{lineHeight: '1.1'}}>Today's AI-Powered<br/>Betting Picks</h1>
          <p className="text-xl text-[#c7c9d3] max-w-xl mb-4 font-medium">Unlock accurate predictions backed by real-time stats and machine learning.</p>
          <div className="flex gap-4 mt-2">
            <button className="btn text-lg px-8 py-3 shadow-lg" style={{boxShadow: '0 2px 16px #ebc48044'}}>View Today's Picks</button>
            <button className="btn secondary text-lg px-8 py-3 border-2 border-primary text-primary bg-transparent hover:bg-primary/10">See Confidence Stats</button>
          </div>
        </div>
      </div>

      {/* Main Content Container */}
      <div className="max-w-5xl mx-auto px-4">
        {/* Tabs & Filters */}
        <div className="bg-card rounded-2xl px-6 py-4 flex flex-wrap items-center gap-4 mb-8 shadow min-h-[64px] border border-[#232b3e]">
          {/* Sports Tabs */}
          <div className="flex gap-2">
            {sportsTabs.map(tab => (
              <button
                key={tab.label}
                className={`flex items-center gap-2 px-5 py-2 rounded-full font-semibold text-base transition border-2 shadow-sm ${sportTab === tab.label ? 'bg-primary text-[#232b3e] border-primary' : 'bg-[#181f32] text-[#f5f6fa] border-[#232b3e] hover:bg-primary/20'}`}
                onClick={() => setSportTab(tab.label)}
                style={{ minWidth: 90 }}
              >
                <span className="text-xl">{tab.icon}</span>
                {tab.label}
              </button>
            ))}
          </div>
          {/* Date Picker */}
          <input
            type="date"
            className="bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 focus:outline-none"
            value={dateFilter}
            onChange={e => setDateFilter(e.target.value)}
          />
          {/* Odds Min */}
          <input
            type="number"
            step="0.01"
            placeholder="Min Odds"
            className="bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 w-24 focus:outline-none"
            value={oddsMin}
            onChange={e => setOddsMin(e.target.value)}
          />
          {/* Odds Max */}
          <input
            type="number"
            step="0.01"
            placeholder="Max Odds"
            className="bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 w-24 focus:outline-none"
            value={oddsMax}
            onChange={e => setOddsMax(e.target.value)}
          />
          {/* Confidence Dropdown */}
          <select
            className="bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 focus:outline-none"
            value={confidence}
            onChange={e => setConfidence(e.target.value)}
          >
            <option value="">Concludence</option>
            <option value="60">60%+</option>
            <option value="70">70%+</option>
            <option value="80">80%+</option>
          </select>
          {/* Odds Label */}
          <span className="ml-auto text-[#a0aec0] text-base font-semibold">Odds</span>
        </div>

        {/* Picks Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-2 gap-8">
          {filteredPicks.length === 0 ? (
            <p className="text-center text-[#8a8a8a] col-span-full">No picks match the filter criteria.</p>
          ) : (
            filteredPicks.map((pick) => {
              const [teamA, teamB] = getTeams(pick.title);
              return (
                <div key={pick.id} className="card relative overflow-hidden p-6 flex flex-col gap-3 min-h-[260px] shadow-xl border border-[#232b3e]">
                  {/* HOT PICK badge */}
                  {pick.confidence >= 80 && (
                    <div className="absolute top-4 right-4 bg-primary text-[#232b3e] px-3 py-1 rounded-full text-xs font-bold flex items-center gap-1 shadow">
                      <span>★</span> HOT PICK
                    </div>
                  )}
                  {/* Model Accuracy badge */}
                  <div className="absolute top-4 left-4 bg-[#232b3e] text-primary px-3 py-1 rounded-full text-xs font-bold flex items-center gap-1 shadow">
                    <span>Model Accuracy:</span> 87%
                  </div>
                  <div className="flex items-center gap-4 mb-2">
                    <img src={teamLogos[teamA] || genielogo.src} alt={teamA} className="w-10 h-10 rounded-full bg-[#181f32] border-2 border-[#232b3e] object-contain" />
                    <span className="text-lg font-bold text-white">{teamA}</span>
                    <span className="text-[#a0aec0] font-bold text-xl">vs</span>
                    <span className="text-lg font-bold text-white">{teamB}</span>
                    <img src={teamLogos[teamB] || genielogo.src} alt={teamB} className="w-10 h-10 rounded-full bg-[#181f32] border-2 border-[#232b3e] object-contain" />
                  </div>
                  <div className="mb-2">
                    <span className="text-accent font-semibold">Pick:</span>
                    <span className="ml-2 text-success font-bold text-lg">{pick.prediction}</span>
                    <span className="ml-4 text-primary font-semibold text-base">{pick.confidence}%</span>
                  </div>
                  {/* Confidence Bar */}
                  <div className="mb-2">
                    <div className="w-full h-2 bg-muted rounded-full overflow-hidden">
                      <div
                        className="h-2 bg-success rounded-full transition-all"
                        style={{ width: `${pick.confidence}%` }}
                      />
                    </div>
                  </div>
                  <div className="flex justify-between items-center mt-auto pt-2">
                    <div>
                      <span className="block text-xs text-[#a0aec0]">Odds</span>
                      <span className="text-lg font-bold text-white">{pick.odds.toFixed(2)}</span>
                    </div>
                    <div>
                      <span className="block text-xs text-[#a0aec0]">Date</span>
                      <span className="text-lg font-bold text-white">{formatDate(pick.date)}</span>
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Bottom Ticker */}
      <div className="fixed bottom-0 left-0 w-full bg-[#181f32] border-t border-[#232b3e] py-2 px-6 flex items-center gap-8 text-primary text-sm font-semibold z-50 shadow-ticker">
        {tickerScores.map((score, idx) => (
          <span key={idx} className="whitespace-nowrap">{score}</span>
        ))}
      </div>
    </div>
  );
};

export default AiPicks;
