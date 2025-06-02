"use client";
import React, { useState, useMemo } from 'react';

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

function formatDate(isoDate: string): string {
  const dateObj = new Date(isoDate);
  if (isNaN(dateObj.getTime())) {
    return isoDate;
  }
  return dateObj.toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

const PickCard: React.FC<{ pick: Pick }> = ({ pick }) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div
      className="bg-[#0a163d] rounded-md p-5 border border-[#1a2a5a] cursor-pointer select-none"
      data-sport={pick.sport}
      data-date={pick.date}
      data-odds={pick.odds.toString()}
    >
      <span className="text-xs font-semibold text-[#5a8cf4] uppercase tracking-wide">
        {pick.sport}
      </span>
      <h2 className="font-bold text-white text-lg mt-1 mb-2">{pick.title}</h2>
      <p className="text-white text-sm mb-4">
        <strong>AI predicts:</strong> {pick.prediction}
      </p>
      <div className="flex justify-between text-xs text-[#8a8a8a] mb-2">
        <div>
          <p className="font-semibold text-white">Confidence</p>
          <p>{pick.confidence} %</p>
        </div>
        <div>
          <p className="font-semibold text-white">Odds</p>
          <p>{pick.odds.toFixed(2)}</p>
        </div>
        <div>
          <p className="font-semibold text-white">Date/Time</p>
          <p>{formatDate(pick.date)}</p>
        </div>
      </div>
      <button
        onClick={(e) => {
          e.stopPropagation();
          setExpanded(!expanded);
        }}
        className="text-[#5a8cf4] font-semibold text-sm focus:outline-none flex items-center"
      >
        {expanded ? (
          <>
            Show Less <span className="ml-1">▴</span>
          </>
        ) : (
          <>
            Show More <span className="ml-1">▾</span>
          </>
        )}
      </button>
      {expanded && (
        <div className="mt-3 text-[#a0a0a0] text-sm whitespace-pre-line">
          {detailedInfoText}
        </div>
      )}
    </div>
  );
};

const AiPicks: React.FC = () => {
  const [sportFilter, setSportFilter] = useState<string>("all");
  const [dateFilter, setDateFilter] = useState<string>("");
  const [oddsMin, setOddsMin] = useState<string>("");
  const [oddsMax, setOddsMax] = useState<string>("");

  const sportsOptions = useMemo(
    () => ["all", ...Array.from(new Set(picks.map((p) => p.sport)))],
    []
  );

  const filteredPicks = useMemo(() => {
    let result = picks.slice();

    if (sportFilter !== "all") {
      result = result.filter((p) => p.sport === sportFilter);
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
    return result;
  }, [sportFilter, dateFilter, oddsMin, oddsMax]);

  return (
    <div className="p-6">
      {/* Filters */}
      <div className="mb-6 grid grid-cols-1 md:grid-cols-4 gap-4">
        {/* Sport Filter */}
        <div>
          <label className="block text-sm font-medium text-white mb-1">
            Sport
          </label>
          <select
            className="w-full bg-[#0a163d] border border-[#1a2a5a] text-white rounded-md p-2"
            value={sportFilter}
            onChange={(e) => setSportFilter(e.target.value)}
          >
            {sportsOptions.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </div>

        {/* Date Filter */}
        <div>
          <label className="block text-sm font-medium text-white mb-1">
            Date
          </label>
          <input
            type="date"
            className="w-full bg-[#0a163d] border border-[#1a2a5a] text-white rounded-md p-2"
            value={dateFilter}
            onChange={(e) => setDateFilter(e.target.value)}
          />
        </div>

        {/* Odds Min */}
        <div>
          <label className="block text-sm font-medium text-white mb-1">
            Odds Min
          </label>
          <input
            type="number"
            step="0.01"
            className="w-full bg-[#0a163d] border border-[#1a2a5a] text-white rounded-md p-2"
            value={oddsMin}
            onChange={(e) => setOddsMin(e.target.value)}
          />
        </div>

        {/* Odds Max */}
        <div>
          <label className="block text-sm font-medium text-white mb-1">
            Odds Max
          </label>
          <input
            type="number"
            step="0.01"
            className="w-full bg-[#0a163d] border border-[#1a2a5a] text-white rounded-md p-2"
            value={oddsMax}
            onChange={(e) => setOddsMax(e.target.value)}
          />
        </div>
      </div>

      <div className="mb-6">
        <button
          onClick={() => {
            setSportFilter("all");
            setDateFilter("");
            setOddsMin("");
            setOddsMax("");
          }}
          className="bg-[#5a8cf4] text-white px-4 py-2 rounded-md"
        >
          Clear Filters
        </button>
      </div>

      {/* Picks Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {filteredPicks.length === 0 ? (
          <p className="text-center text-[#8a8a8a] col-span-full">
            No picks match the filter criteria.
          </p>
        ) : (
          filteredPicks.map((pick) => <PickCard key={pick.id} pick={pick} />)
        )}
      </div>
    </div>
  );
};

export default AiPicks;
