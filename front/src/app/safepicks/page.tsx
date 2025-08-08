"use client";
import React, { useMemo } from "react";
import genielogo from '@/images/genielogo.png';
import DashboardLayout from '../dashboard-layout';
import { useAppDispatch, useAppSelector } from '@/store/hooks';
import { addBet, selectIsBetAdded } from '@/store/betsSlice';



const safePicks = [
  {
    id: 1,
    sport: "Basketball",
    title: "Warriors vs Rockets",
    pick: "Warriors ML",
    confidence: 95,
    odds: -600,
    histWinRate: 98,
    date: "2024-04-28",
  },
  {
    id: 2,
    sport: "Football",
    title: "PSG vs Angers",
    pick: "PSG ML",
    confidence: 93,
    odds: -750,
    histWinRate: 97,
    date: "2024-04-28",
  },
  {
    id: 3,
    sport: "Basketball",
    title: "Celtics vs Pistons",
    pick: "Celtics ML",
    confidence: 92,
    odds: -500,
    histWinRate: 96,
    date: "2024-04-28",
  },
  {
    id: 4,
    sport: "Football",
    title: "Real Madrid vs Almeria",
    pick: "Real Madrid ML",
    confidence: 94,
    odds: -650,
    histWinRate: 97,
    date: "2024-04-28",
  },
  {
    id: 5,
    sport: "Basketball",
    title: "Bucks vs Hornets",
    pick: "Bucks ML",
    confidence: 91,
    odds: -520,
    histWinRate: 95,
    date: "2024-04-28",
  },
];


const teamLogos: Record<string, string> = {
  'Warriors': 'https://upload.wikimedia.org/wikipedia/en/0/01/Golden_State_Warriors_logo.svg',
  'Rockets': 'https://upload.wikimedia.org/wikipedia/en/2/28/Houston_Rockets.svg',
  'PSG': 'https://upload.wikimedia.org/wikipedia/en/a/a7/Paris_Saint-Germain_F.C..svg',
  'Angers': 'https://upload.wikimedia.org/wikipedia/en/5/5c/Angers_SCO_logo.svg',
  'Celtics': 'https://upload.wikimedia.org/wikipedia/en/8/8f/Boston_Celtics.svg',
  'Pistons': 'https://upload.wikimedia.org/wikipedia/en/1/1e/Detroit_Pistons_logo.svg',
  'Real Madrid': 'https://upload.wikimedia.org/wikipedia/en/5/56/Real_Madrid_CF.svg',
  'Almeria': 'https://upload.wikimedia.org/wikipedia/en/5/5a/UD_Almer%C3%ADa_logo.svg',
  'Bucks': 'https://upload.wikimedia.org/wikipedia/en/4/4a/Milwaukee_Bucks_logo.svg',
  'Hornets': 'https://upload.wikimedia.org/wikipedia/en/c/c4/Charlotte_Hornets_%282014%29.svg',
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

function getTeams(title: string) {
  const vs = title.split(/ vs | v | vs. | - /i);
  return vs.length === 2 ? vs : [title, ''];
}

const SafePicks: React.FC = () => {
  const dispatch = useAppDispatch();
  const filteredPicks = useMemo(() => safePicks.filter(p => p.odds <= -400), []);

  const handleAddToBets = (pick: typeof safePicks[0]) => {
    dispatch(addBet({
      id: pick.id,
      sport: pick.sport,
      title: pick.title,
      pick: pick.pick,
      confidence: pick.confidence,
      odds: pick.odds,
      date: pick.date,
      source: 'safepicks'
    }));
  };

  return (
    <DashboardLayout>
      <div className="bg-[#101624] px-4 md:px-8 py-8 w-full">
        <div className="mb-8">
          <h1 className="text-4xl font-extrabold text-primary mb-2">Safe Picks</h1>
          <p className="text-[#a0aec0] text-lg max-w-xl">
            These are high-probability picks (heavy favorites, e.g. -500 or lower) with strong historical win rates. They are not guaranteed, but are statistically the most likely to win based on past data and current odds.
          </p>
        </div>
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
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Hist. Win Rate</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Date</th>
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#232b3e]">
                {filteredPicks.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="px-6 py-8 text-center text-[#8a8a8a]">
                      No safe picks available.
                    </td>
                  </tr>
                ) : (
                  filteredPicks.map((pick) => {
                    const [teamA, teamB] = getTeams(pick.title);
                    return (
                      <tr key={pick.id} className="hover:bg-[#232b3e]/30 transition-colors">
                        <td className="px-6 py-4 whitespace-nowrap">
                          <div className="flex items-center gap-2">
                            <span className="text-lg">
                              {pick.sport === 'Basketball' ? '🏀' : pick.sport === 'Football' ? '⚽' : '🎯'}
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
                              <div className="h-2 bg-green-400 rounded-full transition-all" style={{ width: `${pick.confidence}%` }} />
                            </div>
                          </div>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-medium text-blue-300">{pick.odds}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-bold text-blue-400">{pick.histWinRate}%</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm text-[#a0aec0]">{formatDate(pick.date)}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          {(() => {
                            const isAdded = useAppSelector(selectIsBetAdded(pick.id, 'safepicks'));
                            return (
                              <button
                                onClick={() => handleAddToBets(pick)}
                                className={`${isAdded ? 'bg-green-500 text-white' : 'bg-yellow-500 text-[#FFFFFF]'} px-3 py-1 rounded-lg text-xs font-semibold transition-colors`}
                                disabled={isAdded}
                              >
                                {isAdded ? 'Added to Your Bets' : 'Add to Your Bets'}
                              </button>
                            );
                          })()}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
};

export default SafePicks; 
