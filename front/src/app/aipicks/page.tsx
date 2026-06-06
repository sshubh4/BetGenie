"use client";
import React, { useState, useMemo, useEffect } from 'react';
import genielogo from '@/images/genielogo.png';
import DashboardLayout from '../dashboard-layout';
import { useAppDispatch, useAppSelector } from '@/store/hooks';
import { addBet, selectIsBetAdded } from '@/store/betsSlice';

interface Pick {
  id: number;
  sport: string;
  matchup: string;
  pick: string;
  confidence: number;
  odds: string;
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
  'Liverpool': 'https://upload.wikimedia.org/wikipedia/en/0/0c/Liverpool_FC.svg',
  'Manchester City': 'https://upload.wikimedia.org/wikipedia/en/e/eb/Manchester_City_FC_badge.svg',
  'Celtics': 'https://upload.wikimedia.org/wikipedia/en/8/8f/Boston_Celtics.svg',
  'Bayern Munich': 'https://upload.wikimedia.org/wikipedia/commons/1/1b/FC_Bayern_M%C3%BCnchen_logo_%282017%29.svg',
  'Dortmund': 'https://upload.wikimedia.org/wikipedia/commons/6/67/Borussia_Dortmund_logo.svg',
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
  const vs = title.split(/ vs | v | vs\. | - /i);
  if (vs.length === 2) {
    return [vs[0].trim(), vs[1].trim()];
  }
  // If no proper vs format, try to create a reasonable display
  if (title.length > 10) {
    const mid = Math.floor(title.length / 2);
    return [title.substring(0, mid).trim(), title.substring(mid).trim()];
  }
  return [title, 'TBD'];
}

const sportsTabs = [
  { label: 'All', icon: '🎯' },
  { label: 'NFL', icon: '🏈' },
  { label: 'Soccer', icon: '⚽' },
  { label: 'NBA', icon: '🏀' },
  { label: 'MLB', icon: '⚾' },
];

// Separate component for each pick row to fix hooks issue
const PickRow: React.FC<{pick: Pick, onAddToBets: (pick: Pick) => void}> = ({ pick, onAddToBets }) => {
  const isAdded = useAppSelector(selectIsBetAdded(pick.id, 'aipicks'));
  const [teamA, teamB] = getTeams(pick.matchup);
  
  return (
    <tr className="hover:bg-[#232b3e]/30 transition-colors">
      <td className="px-6 py-4 whitespace-nowrap">
        <div className="flex items-center gap-2">
          <span className="text-lg">
            {pick.sport === 'Basketball' || pick.sport === 'NBA' ? '🏀' : 
             pick.sport === 'Football' || pick.sport === 'NFL' ? '🏈' : 
             pick.sport === 'Baseball' || pick.sport === 'MLB' ? '⚾' : '🎯'}
          </span>
          <span className="text-sm font-medium text-[#f5f6fa]">{pick.sport}</span>
        </div>
      </td>
      <td className="px-6 py-4 whitespace-nowrap">
        <div className="flex items-center gap-3">
          <img src={teamLogos[teamA] || genielogo.src} alt={teamA} className="w-6 h-6 rounded-full bg-[#232b3e] object-contain" />
          <span className="text-sm font-medium text-[#f5f6fa]">{teamA}</span>
          <span className="text-[#a0aec0] font-bold">vs</span>
          <span className="text-sm font-medium text-[#f5f6fa]">{teamB}</span>
          <img src={teamLogos[teamB] || genielogo.src} alt={teamB} className="w-6 h-6 rounded-full bg-[#232b3e] object-contain" />
        </div>
      </td>
      <td className="px-6 py-4 whitespace-nowrap">
        <span className="text-sm font-bold text-green-400">{pick.pick}</span>
      </td>
      <td className="px-6 py-4 whitespace-nowrap">
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium text-[#f5f6fa]">{pick.confidence}%</span>
          <div className="w-16 h-2 bg-[#232b3e] rounded-full overflow-hidden">
            <div
              className="h-2 bg-green-400 rounded-full transition-all"
              style={{ width: `${pick.confidence}%` }}
            />
          </div>
          {pick.confidence >= 80 && (
            <span className="text-xs bg-primary text-[#232b3e] px-2 py-1 rounded-full font-bold">HOT</span>
          )}
        </div>
      </td>
      <td className="px-6 py-4 whitespace-nowrap">
        <span className="text-sm font-medium text-primary">{pick.odds}</span>
      </td>
      <td className="px-6 py-4 whitespace-nowrap">
        <span className="text-sm text-[#a0aec0]">{formatDate(pick.date)}</span>
      </td>
      <td className="px-6 py-4 whitespace-nowrap">
        <button
          onClick={() => onAddToBets(pick)}
          className={`${isAdded ? 'bg-green-500 text-white' : 'bg-yellow-500 text-[#FFFFFF]'} px-3 py-1 rounded-lg text-xs font-semibold transition-colors`}
          disabled={isAdded}
        >
          {isAdded ? 'Added to Your Bets' : 'Add to Your Bets'}
        </button>
      </td>
    </tr>
  );
};

const AiPicks: React.FC = () => {
  const dispatch = useAppDispatch();
  const [sportTab, setSportTab] = useState('All');
  const [dateFilter, setDateFilter] = useState('');
  const [oddsMin, setOddsMin] = useState('');
  const [oddsMax, setOddsMax] = useState('');
  const [confidence, setConfidence] = useState('');
  const [picks, setPicks] = useState<Pick[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Fetch AI picks from backend
  useEffect(() => {
    const fetchAIPicks = async () => {
      try {
        setLoading(true);
        const response = await fetch('http://localhost:8080/aipicks');
        
        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        console.log('Raw backend data:', data);
        
        // Transform backend data to match frontend interface
        const transformedPicks = data.map((pick: any, index: number) => {
          // Handle date conversion from backend timestamp
          let dateStr = new Date().toISOString().split('T')[0]; // default to today
          if (pick.date) {
            try {
              if (pick.date.includes('T')) {
                // Backend sends full timestamp like "1111-11-11T00:00:00Z"
                dateStr = pick.date.split('T')[0];
              } else {
                dateStr = pick.date;
              }
            } catch (err) {
              console.warn('Date parsing error:', err);
            }
          }
          
          return {
            id: index + 1,
            sport: pick.sport || 'Unknown',
            matchup: pick.matchup || 'TBD vs TBD', // Ensure proper format for getTeams
            pick: pick.pick || 'TBD',
            confidence: pick.confidence || 0,
            odds: pick.odds || '+100',
            date: dateStr
          };
        });
        
        console.log('Transformed picks:', transformedPicks);
        console.log('Sample transformed pick:', transformedPicks[0]);
        setPicks(transformedPicks);
        console.log('✅ Picks state updated, length:', transformedPicks.length);
        setError(null);
      } catch (err) {
        console.error('Error fetching AI picks:', err);
        setError('Failed to load AI picks. Please try again later.');
        // Fallback to empty array
        setPicks([]);
      } finally {
        setLoading(false);
      }
    };

    fetchAIPicks();
  }, []);

  const handleAddToBets = (pick: Pick) => {
    dispatch(addBet({
      id: pick.id,
      sport: pick.sport,
      title: pick.matchup,
      prediction: pick.pick,
      confidence: pick.confidence,
      odds: typeof pick.odds === 'string' ? parseFloat(pick.odds.replace(/[^\d.-]/g, '')) || 0 : pick.odds,
      date: pick.date,
      source: 'aipicks'
    }));
  };

  const filteredPicks = useMemo(() => {
    console.log('🔍 Filtering picks:', {
      totalPicks: picks.length,
      sportTab,
      filters: { dateFilter, oddsMin, oddsMax, confidence }
    });
    
    let result = picks.slice();
    if (sportTab !== 'All') {
      result = result.filter((p) => p.sport.toLowerCase() === sportTab.toLowerCase());
    }
    if (dateFilter) {
      result = result.filter((p) => p.date === dateFilter);
    }
    const minVal = parseFloat(oddsMin);
    if (!isNaN(minVal)) {
      result = result.filter((p) => {
        const numericOdds = typeof p.odds === 'string' ? parseFloat(p.odds.replace(/[^\d.-]/g, '')) || 0 : p.odds;
        return numericOdds >= minVal;
      });
    }
    const maxVal = parseFloat(oddsMax);
    if (!isNaN(maxVal)) {
      result = result.filter((p) => {
        const numericOdds = typeof p.odds === 'string' ? parseFloat(p.odds.replace(/[^\d.-]/g, '')) || 0 : p.odds;
        return numericOdds <= maxVal;
      });
    }
    const confVal = parseFloat(confidence);
    if (!isNaN(confVal)) {
      result = result.filter((p) => p.confidence >= confVal);
    }
    
    console.log('✅ Final filtered picks:', result.length);
    return result;
  }, [picks, sportTab, dateFilter, oddsMin, oddsMax, confidence]);

  return (
    <DashboardLayout>
      <div className="bg-[#101624] px-4 md:px-8 py-8 w-full">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-4xl font-extrabold text-primary mb-2">AI Picks</h1>
          <p className="text-[#a0aec0] text-lg">Today's best AI-powered betting predictions</p>
        </div>

        {/* Tabs & Filters */}
        <div className="bg-[#181f32] rounded-2xl px-6 py-4 flex flex-wrap items-center gap-4 mb-8 shadow border border-[#232b3e]">
          {/* Sports Tabs */}
          <div className="flex gap-2">
            {sportsTabs.map(tab => (
              <button
                key={tab.label}
                className={`flex items-center gap-2 px-4 py-2 rounded-lg font-semibold text-sm transition border ${sportTab === tab.label ? 'bg-primary text-[#232b3e] border-primary' : 'bg-[#232b3e] text-[#f5f6fa] border-[#232b3e] hover:bg-primary/20'}`}
                onClick={() => setSportTab(tab.label)}
              >
                <span className="text-lg">{tab.icon}</span>
                {tab.label}
              </button>
            ))}
          </div>
          
          {/* Filters */}
          <div className="flex gap-3 ml-auto">
            <input
              type="date"
              className="bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 focus:outline-none text-sm"
              value={dateFilter}
              onChange={e => setDateFilter(e.target.value)}
            />
            <input
              type="number"
              step="0.01"
              placeholder="Min Odds"
              className="bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 w-24 focus:outline-none text-sm"
              value={oddsMin}
              onChange={e => setOddsMin(e.target.value)}
            />
            <input
              type="number"
              step="0.01"
              placeholder="Max Odds"
              className="bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 w-24 focus:outline-none text-sm"
              value={oddsMax}
              onChange={e => setOddsMax(e.target.value)}
            />
            <select
              className="bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 focus:outline-none text-sm"
              value={confidence}
              onChange={e => setConfidence(e.target.value)}
            >
              <option value="">Confidence</option>
              <option value="60">60%+</option>
              <option value="70">70%+</option>
              <option value="80">80%+</option>
            </select>
          </div>
        </div>

        {/* Picks List */}
        <div className="bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead className="bg-[#232b3e]">
                <tr>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Sport</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Matchup</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Pick</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Confidence</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Odds</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Date</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#232b3e]">
                {loading ? (
                  <tr>
                    <td colSpan={7} className="px-6 py-8 text-center text-[#8a8a8a]">
                      Loading AI picks...
                    </td>
                  </tr>
                ) : error ? (
                  <tr>
                    <td colSpan={7} className="px-6 py-8 text-center text-red-400">
                      {error}
                    </td>
                  </tr>
                ) : filteredPicks.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-6 py-8 text-center text-[#8a8a8a]">
                      No picks match the filter criteria.
                    </td>
                  </tr>
                ) : (
                  filteredPicks.map((pick) => <PickRow key={pick.id} pick={pick} onAddToBets={handleAddToBets} />)
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
};

export default AiPicks;
