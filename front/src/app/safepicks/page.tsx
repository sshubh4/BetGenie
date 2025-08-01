"use client";
import React, { useMemo } from "react";
import Image from 'next/image';
import genielogo from '@/images/genielogo.png';
import DashboardLayout from '../dashboard-layout';
import { useAppDispatch, useAppSelector } from '@/store/hooks';
import { addBet } from '@/store/betsSlice';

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

  // Get all bets from Redux store
  const allBets = useAppSelector(state => state.bets.bets);

  // Helper function to check if a bet is added
  const isBetAdded = (pickId: number, source: string) => {
    return allBets.some(bet => bet.id === pickId && bet.source === source);
  };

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
      <div className="bg-[#101624] px-4 md:px-8 py-4 md:py-8 w-full">
        <div className="mb-6 md:mb-8">
          <h1 className="text-2xl md:text-4xl font-extrabold text-primary mb-2">Safe Picks</h1>
          <p className="text-[#a0aec0] text-sm md:text-lg max-w-xl">
            These are high-probability picks (heavy favorites, e.g. -500 or lower) with strong historical win rates. They are not guaranteed, but are statistically the most likely to win based on past data and current odds.
          </p>
        </div>

        {/* Mobile Cards View */}
        <div className="lg:hidden space-y-4">
          {filteredPicks.length === 0 ? (
            <div className="text-center py-8">
              <div className="text-4xl mb-4">🎯</div>
              <h3 className="text-lg font-semibold text-[#f5f6fa] mb-2">No safe picks available</h3>
              <p className="text-[#a0aec0]">Check back later for new picks!</p>
            </div>
          ) : (
            filteredPicks.map((pick) => {
              const [teamA, teamB] = getTeams(pick.title);
              const isAdded = isBetAdded(pick.id, 'safepicks');
              
              return (
                <div key={pick.id} className="bg-[#181f32] rounded-xl shadow-lg border border-[#232b3e] p-4">
                  {/* Header */}
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-2">
                      <span className="text-lg">
                        {pick.sport === 'Basketball' ? '🏀' : pick.sport === 'Football' ? '⚽' : '🎯'}
                      </span>
                      <span className="text-sm font-medium text-[#f5f6fa]">{pick.sport}</span>
                    </div>
                    <span className="text-xs text-[#a0aec0]">{formatDate(pick.date)}</span>
                  </div>

                  {/* Matchup */}
                  <div className="flex items-center justify-center gap-3 mb-4">
                    <div className="flex items-center gap-2">
                      <Image 
                        src={teamLogos[teamA] || genielogo.src} 
                        alt={teamA} 
                        width={24} 
                        height={24} 
                        className="rounded-full bg-[#232b3e] object-contain" 
                      />
                      <span className="text-sm font-medium text-[#f5f6fa]">{teamA}</span>
                    </div>
                    <span className="text-[#a0aec0] font-bold text-sm">vs</span>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium text-[#f5f6fa]">{teamB}</span>
                      <Image 
                        src={teamLogos[teamB] || genielogo.src} 
                        alt={teamB} 
                        width={24} 
                        height={24} 
                        className="rounded-full bg-[#232b3e] object-contain" 
                      />
                    </div>
                  </div>

                  {/* Pick */}
                  <div className="text-center mb-4">
                    <span className="text-lg font-bold text-green-400">{pick.pick}</span>
                  </div>

                  {/* Stats Grid */}
                  <div className="grid grid-cols-3 gap-3 mb-4">
                    <div className="text-center">
                      <div className="text-xs text-[#a0aec0] mb-1">Confidence</div>
                      <div className="text-sm font-bold text-[#f5f6fa]">{pick.confidence}%</div>
                      <div className="w-full h-1 bg-[#232b3e] rounded-full overflow-hidden mt-1">
                        <div className="h-1 bg-green-400 rounded-full transition-all" style={{ width: `${pick.confidence}%` }} />
                      </div>
                    </div>
                    <div className="text-center">
                      <div className="text-xs text-[#a0aec0] mb-1">Odds</div>
                      <div className="text-sm font-bold text-blue-300">{pick.odds}</div>
                    </div>
                    <div className="text-center">
                      <div className="text-xs text-[#a0aec0] mb-1">Win Rate</div>
                      <div className="text-sm font-bold text-blue-400">{pick.histWinRate}%</div>
                    </div>
                  </div>

                  {/* Action Button */}
                  <button
                    onClick={() => handleAddToBets(pick)}
                    className={`w-full ${isAdded ? 'bg-green-500 text-white' : 'bg-gold text-[#232b3e]'} px-4 py-2 rounded-lg text-sm font-semibold transition-colors`}
                    disabled={isAdded}
                  >
                    {isAdded ? 'Added to Your Bets' : 'Add to Your Bets'}
                  </button>
                </div>
              );
            })
          )}
        </div>

        {/* Desktop Table View */}
        <div className="hidden lg:block bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden">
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
                    const isAdded = isBetAdded(pick.id, 'safepicks');
                    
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
                            <Image 
                              src={teamLogos[teamA] || genielogo.src} 
                              alt={teamA} 
                              width={24} 
                              height={24} 
                              className="rounded-full bg-[#232b3e] object-contain" 
                            />
                            <span className="text-sm font-medium text-[#f5f6fa]">{teamA}</span>
                            <span className="text-[#a0aec0] font-bold">vs</span>
                            <span className="text-sm font-medium text-[#f5f6fa]">{teamB}</span>
                            <Image 
                              src={teamLogos[teamB] || genielogo.src} 
                              alt={teamB} 
                              width={24} 
                              height={24} 
                              className="rounded-full bg-[#232b3e] object-contain" 
                            />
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
                          <button
                            onClick={() => handleAddToBets(pick)}
                            className={`${isAdded ? 'bg-green-500 text-white' : 'bg-gold text-[#232b3e]'} px-3 py-1 rounded-lg text-xs font-semibold transition-colors`}
                            disabled={isAdded}
                          >
                            {isAdded ? 'Added to Your Bets' : 'Add to Your Bets'}
                          </button>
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