"use client";
import React, { useState, useMemo } from 'react';
import genielogo from '@/images/genielogo.png';
import DashboardLayout from '../dashboard-layout';
import { useAppDispatch, useAppSelector } from '@/store/hooks';
import { removeBet, selectBets } from '@/store/betsSlice';

interface UserBet {
  id: number;
  sport: string;
  matchup: string;
  pick: string;
  confidence: number;
  odds: number;
  date: string;
  status: 'pending' | 'won' | 'lost' | 'push';
  units: number;
  result?: string;
  profit?: number;
}

// Mock data for user's bets
const userBets: UserBet[] = [
  {
    id: 1,
    sport: "NBA",
    matchup: "Lakers vs Celtics",
    pick: "Lakers -3.5",
    confidence: 78,
    odds: 2.10,
    date: "2024-01-15",
    status: "won",
    units: 2,
    result: "Lakers 108 - 102 Celtics",
    profit: 2.2
  },
  {
    id: 2,
    sport: "NFL",
    matchup: "Eagles vs Cowboys",
    pick: "Eagles ML",
    confidence: 72,
    odds: 1.83,
    date: "2024-01-15",
    status: "lost",
    units: 1.5,
    result: "Cowboys 24 - 21 Eagles",
    profit: -1.5
  },
  {
    id: 3,
    sport: "MLB",
    matchup: "Yankees vs Red Sox",
    pick: "Over 8.5",
    confidence: 68,
    odds: 2.05,
    date: "2024-01-15",
    status: "pending",
    units: 1,
    profit: 0
  },
  {
    id: 4,
    sport: "NBA",
    matchup: "Warriors vs Nuggets",
    pick: "Warriors +2.5",
    confidence: 65,
    odds: 2.15,
    date: "2024-01-16",
    status: "pending",
    units: 1,
    profit: 0
  },
  {
    id: 5,
    sport: "NFL",
    matchup: "Chiefs vs Bills",
    pick: "Chiefs -1.5",
    confidence: 71,
    odds: 1.91,
    date: "2024-01-16",
    status: "pending",
    units: 2,
    profit: 0
  },
  {
    id: 6,
    sport: "NBA",
    matchup: "Heat vs Bucks",
    pick: "Heat ML",
    confidence: 75,
    odds: 2.20,
    date: "2024-01-14",
    status: "won",
    units: 1.5,
    result: "Heat 115 - 108 Bucks",
    profit: 1.8
  },
  {
    id: 7,
    sport: "MLB",
    matchup: "Dodgers vs Giants",
    pick: "Under 7.5",
    confidence: 70,
    odds: 1.95,
    date: "2024-01-14",
    status: "lost",
    units: 1,
    result: "Dodgers 8 - 4 Giants",
    profit: -1
  }
];

const YourBets: React.FC = () => {
  const [statusFilter, setStatusFilter] = useState('all');
  const [sportFilter, setSportFilter] = useState('all');
  const dispatch = useAppDispatch();

  // Get bets from Redux store
  const reduxBets = useAppSelector(selectBets);

  // Combine Redux bets with mock data for now (in a real app, you'd only use Redux bets)
  // This is just to show both the added bets and some example completed bets
  const allBets = useMemo(() => {
    // Convert Redux bets to the UserBet format
    const convertedReduxBets = reduxBets.map(bet => ({
      id: bet.id,
      sport: bet.sport,
      matchup: bet.title || bet.matchup || '',
      pick: bet.pick || bet.prediction || '',
      confidence: bet.confidence,
      odds: bet.odds,
      date: bet.date,
      status: bet.status || 'pending',
      units: bet.units || 1,
      result: bet.result || '',
      profit: bet.profit || 0,
      source: bet.source
    }));

    // Return only Redux bets
    return convertedReduxBets;
  }, [reduxBets]);

  const handleRemoveBet = (id: number, source: string) => {
    dispatch(removeBet({ id, source }));
  };

  const filteredBets = useMemo(() => {
    let result = allBets.slice();
    if (statusFilter !== 'all') {
      result = result.filter(bet => bet.status === statusFilter);
    }
    if (sportFilter !== 'all') {
      result = result.filter(bet => bet.sport.toLowerCase() === sportFilter.toLowerCase());
    }
    return result;
  }, [allBets, statusFilter, sportFilter]);

  // Calculate stats
  const stats = useMemo(() => {
    const completedBets = allBets.filter(bet => bet.status !== 'pending');
    const wonBets = completedBets.filter(bet => bet.status === 'won');
    const lostBets = completedBets.filter(bet => bet.status === 'lost');

    const totalUnits = completedBets.reduce((sum, bet) => sum + (bet.units || 0), 0);
    const totalProfit = completedBets.reduce((sum, bet) => sum + (bet.profit || 0), 0);
    const winRate = completedBets.length > 0 ? (wonBets.length / completedBets.length) * 100 : 0;
    const roi = totalUnits > 0 ? (totalProfit / totalUnits) * 100 : 0;

    return {
      totalBets: allBets.length,
      completedBets: completedBets.length,
      wonBets: wonBets.length,
      lostBets: lostBets.length,
      totalUnits,
      totalProfit,
      winRate,
      roi
    };
  }, [allBets]);

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'won': return 'text-green-400';
      case 'lost': return 'text-red-400';
      case 'pending': return 'text-yellow-400';
      case 'push': return 'text-gray-400';
      default: return 'text-gray-400';
    }
  };

  const getStatusBg = (status: string) => {
    switch (status) {
      case 'won': return 'bg-green-400/20 border-green-400/30';
      case 'lost': return 'bg-red-400/20 border-red-400/30';
      case 'pending': return 'bg-yellow-400/20 border-yellow-400/30';
      case 'push': return 'bg-gray-400/20 border-gray-400/30';
      default: return 'bg-gray-400/20 border-gray-400/30';
    }
  };

  return (
    <DashboardLayout>
      <div className="bg-[#101624] px-4 md:px-8 py-8 w-full">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-4xl font-extrabold text-primary mb-2">Your Bets</h1>
          <p className="text-[#a0aec0] text-lg">Track your AI picks and performance</p>
        </div>

        {/* Performance Summary */}
        <section className="mb-10">
          <h2 className="text-2xl font-bold text-primary mb-6 tracking-wide">Performance Summary</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
            <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
              <div className="text-3xl font-bold text-gold mb-2 drop-shadow">{stats.totalProfit > 0 ? '+' : ''}{stats.totalProfit.toFixed(1)}u</div>
              <div className="text-[#f5f6fa] text-lg">Total Profit</div>
            </div>
            <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
              <div className="text-3xl font-bold text-green-400 mb-2 drop-shadow">{stats.winRate.toFixed(1)}%</div>
              <div className="text-[#f5f6fa] text-lg">Win Rate</div>
            </div>
            <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
              <div className="text-3xl font-bold text-blue-400 mb-2 drop-shadow">{stats.completedBets}</div>
              <div className="text-[#f5f6fa] text-lg">Completed Bets</div>
            </div>
            <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
              <div className="text-3xl font-bold text-primary mb-2 drop-shadow">{stats.roi > 0 ? '+' : ''}{stats.roi.toFixed(1)}%</div>
              <div className="text-[#f5f6fa] text-lg">ROI</div>
            </div>
          </div>
        </section>

        {/* Filters */}
        <section className="mb-8">
          <div className="bg-[#181f32] rounded-2xl px-6 py-4 flex flex-wrap items-center gap-4 shadow border border-[#232b3e]">
            <div className="flex gap-2">
              <button
                className={`px-4 py-2 rounded-lg font-semibold text-sm transition ${statusFilter === 'all' ? 'bg-primary text-[#232b3e]' : 'bg-[#232b3e] text-[#f5f6fa] hover:bg-primary/20'}`}
                onClick={() => setStatusFilter('all')}
              >
                All
              </button>
              <button
                className={`px-4 py-2 rounded-lg font-semibold text-sm transition ${statusFilter === 'pending' ? 'bg-primary text-[#232b3e]' : 'bg-[#232b3e] text-[#f5f6fa] hover:bg-primary/20'}`}
                onClick={() => setStatusFilter('pending')}
              >
                Pending
              </button>
              <button
                className={`px-4 py-2 rounded-lg font-semibold text-sm transition ${statusFilter === 'won' ? 'bg-primary text-[#232b3e]' : 'bg-[#232b3e] text-[#f5f6fa] hover:bg-primary/20'}`}
                onClick={() => setStatusFilter('won')}
              >
                Won
              </button>
              <button
                className={`px-4 py-2 rounded-lg font-semibold text-sm transition ${statusFilter === 'lost' ? 'bg-primary text-[#232b3e]' : 'bg-[#232b3e] text-[#f5f6fa] hover:bg-primary/20'}`}
                onClick={() => setStatusFilter('lost')}
              >
                Lost
              </button>
            </div>
            <select
              className="bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] rounded-lg px-3 py-2 focus:outline-none"
              value={sportFilter}
              onChange={(e) => setSportFilter(e.target.value)}
            >
              <option value="all">All Sports</option>
              <option value="NBA">NBA</option>
              <option value="NFL">NFL</option>
              <option value="MLB">MLB</option>
              <option value="Soccer">Soccer</option>
            </select>
          </div>
        </section>

        {/* Bets Table */}
        <section>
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
                    <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Units</th>
                    <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Status</th>
                    <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Result</th>
                    <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Profit</th>
                    <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#232b3e]">
                  {filteredBets.map((bet) => (
                    <tr key={bet.id} className="hover:bg-[#232b3e]/30 transition-colors">
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-sm font-medium text-[#f5f6fa]">{bet.sport}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-sm font-medium text-[#f5f6fa]">{bet.matchup}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-sm font-bold text-green-400">{bet.pick}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-medium text-[#f5f6fa]">{bet.confidence}%</span>
                          <div className="w-16 h-2 bg-[#232b3e] rounded-full overflow-hidden">
                            <div
                              className="h-2 bg-green-400 rounded-full"
                              style={{ width: `${bet.confidence}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-sm font-medium text-primary">{bet.odds}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-sm font-medium text-gold">{bet.units}u</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className={`inline-flex px-2 py-1 text-xs font-semibold rounded-full border ${getStatusBg(bet.status)} ${getStatusColor(bet.status)}`}>
                          {bet.status.toUpperCase()}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-sm text-[#a0aec0]">{bet.result || '-'}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className={`text-sm font-bold ${bet.profit && bet.profit > 0 ? 'text-green-400' : bet.profit && bet.profit < 0 ? 'text-red-400' : 'text-[#a0aec0]'}`}>
                          {bet.profit !== undefined ? (bet.profit > 0 ? '+' : '') + bet.profit.toFixed(1) + 'u' : '-'}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <button
                          onClick={() => handleRemoveBet(bet.id, bet.source || 'aipicks')}
                          className="bg-red-500 text-white px-3 py-1 rounded-lg text-xs font-semibold hover:bg-red-600 transition-colors"
                        >
                          Remove
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Empty State */}
        {filteredBets.length === 0 && (
          <div className="text-center py-12">
            <div className="text-6xl mb-4">🎯</div>
            <h3 className="text-xl font-semibold text-[#f5f6fa] mb-2">No bets found</h3>
            <p className="text-[#a0aec0] mb-6">Start adding AI picks to your bets to track your performance!</p>
            <a href="/aipicks" className="bg-primary text-white px-6 py-3 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors">
              Browse AI Picks
            </a>
          </div>
        )}
      </div>
    </DashboardLayout>
  );
};

export default YourBets;