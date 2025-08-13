"use client";
import React, { useMemo, useEffect, useState } from "react";
import genielogo from '@/images/genielogo.png';
import DashboardLayout from '../dashboard-layout';
import { useAppDispatch, useAppSelector } from '@/store/hooks';
import { addBet, selectIsBetAdded } from '@/store/betsSlice';



interface SafePick {
  id: number;
  sport: string;
  matchup: string;
  pick: string;
  confidence: number;
  odds: string;
  historical_win_rate: number;
  date: string;
}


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
  const [safePicks, setSafePicks] = useState<SafePick[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Fetch safe picks from backend
  useEffect(() => {
    const fetchSafePicks = async () => {
      try {
        setLoading(true);
        const response = await fetch('http://localhost:8080/safepicks');
        
        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Transform backend data to match frontend interface
        const transformedPicks = data.map((pick: any, index: number) => ({
          id: index + 1,
          sport: pick.sport || 'Unknown',
          matchup: pick.matchup || 'TBD',
          pick: pick.pick || 'TBD',
          confidence: pick.confidence || 0,
          odds: pick.odds || '-400',
          historical_win_rate: pick.historical_win_rate || pick.histWinRate || 0,
          date: pick.date || new Date().toISOString().split('T')[0]
        }));
        
        setSafePicks(transformedPicks);
        setError(null);
      } catch (err) {
        console.error('Error fetching safe picks:', err);
        setError('Failed to load safe picks. Please try again later.');
        setSafePicks([]);
      } finally {
        setLoading(false);
      }
    };

    fetchSafePicks();
  }, []);

  const filteredPicks = useMemo(() => {
    return safePicks.filter(p => {
      const numericOdds = parseInt(p.odds.replace(/[^\d-]/g, '')) || 0;
      return numericOdds <= -400;
    });
  }, [safePicks]);

  const handleAddToBets = (pick: SafePick) => {
    dispatch(addBet({
      id: pick.id,
      sport: pick.sport,
      title: pick.matchup,
      pick: pick.pick,
      confidence: pick.confidence,
      odds: typeof pick.odds === 'string' ? parseInt(pick.odds.replace(/[^\d-]/g, '')) || 0 : pick.odds,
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
                {loading ? (
                  <tr>
                    <td colSpan={8} className="px-6 py-8 text-center text-[#8a8a8a]">
                      Loading safe picks...
                    </td>
                  </tr>
                ) : error ? (
                  <tr>
                    <td colSpan={8} className="px-6 py-8 text-center text-red-400">
                      {error}
                    </td>
                  </tr>
                ) : filteredPicks.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="px-6 py-8 text-center text-[#8a8a8a]">
                      No safe picks available.
                    </td>
                  </tr>
                ) : (
                  filteredPicks.map((pick) => {
                    const [teamA, teamB] = getTeams(pick.matchup);
                    return (
                      <tr key={pick.id} className="hover:bg-[#232b3e]/30 transition-colors">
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
                              <div className="h-2 bg-green-400 rounded-full transition-all" style={{ width: `${pick.confidence}%` }} />
                            </div>
                          </div>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-medium text-blue-300">{pick.odds}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-bold text-blue-400">{pick.historical_win_rate}%</span>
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
                                className={`${isAdded ? 'bg-green-500 text-white' : 'bg-gold text-[#FFFFFF]'} px-3 py-1 rounded-lg text-xs font-semibold transition-colors`}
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
