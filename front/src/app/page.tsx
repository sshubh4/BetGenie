"use client";
import React from 'react';
import { useAppSelector, useAppDispatch } from '@/store/hooks';
import { login } from '@/store/authSlice';
import DashboardLayout from './dashboard-layout';
import Navbar from '@/components/navigation/navbar';
import ModalContainer from '@/components/modals/modalcontroller';

const todayBestPick = {
  sport: "NBA",
  matchup: "Lakers vs Celtics",
  pick: "Lakers -3.5",
  confidence: 78,
  odds: "+110",
  units: 2,
};

const topArb = {
  event: "Yankees vs Red Sox",
  bookA: "Yankees +120",
  bookB: "Red Sox +125",
  edge: "2.1%",
};

const perfSummary = {
  units: "+13.2",
  winRate: "62%",
  streak: "+4",
  roi: "+8.5%",
};

const quickStats = [
  { label: "Total Picks (30d)", value: 87 },
  { label: "Arbitrage Found", value: 19 },
  { label: "Best Day", value: "+5.2u" },
  { label: "Worst Day", value: "-2.1u" },
];

// User-specific stats (from "Your Bets")
const userStats = [
  { label: "Your Bets", value: 7 },
  { label: "Win Rate", value: "57%" },
  { label: "Total Profit", value: "+1.5u" },
  { label: "ROI", value: "+12.3%" },
];

// Latest picks data (for both dashboard and landing)
const latestPicks = [
  {
    id: 1,
    sport: "NBA",
    matchup: "Lakers vs Celtics",
    pick: "Lakers -3.5",
    confidence: 78,
    odds: "+110",
    date: "2024-06-01",
    status: "won"
  },
  {
    id: 2,
    sport: "NFL",
    matchup: "Eagles vs Cowboys",
    pick: "Eagles ML",
    confidence: 72,
    odds: "-120",
    date: "2024-05-30",
    status: "won"
  },
  {
    id: 3,
    sport: "MLB",
    matchup: "Yankees vs Red Sox",
    pick: "Over 8.5",
    confidence: 68,
    odds: "+105",
    date: "2024-05-29",
    status: "won"
  },
  {
    id: 4,
    sport: "NBA",
    matchup: "Warriors vs Nuggets",
    pick: "Warriors +2.5",
    confidence: 65,
    odds: "+115",
    date: "2024-05-28",
    status: "won"
  },
  {
    id: 5,
    sport: "NFL",
    matchup: "Chiefs vs Bills",
    pick: "Chiefs -1.5",
    confidence: 71,
    odds: "-110",
    date: "2024-05-27",
    status: "won"
  },
  {
    id: 6,
    sport: "NBA",
    matchup: "Heat vs Bucks",
    pick: "Heat ML",
    confidence: 80,
    odds: "+120",
    date: "2024-05-26",
    status: "won"
  },
  {
    id: 7,
    sport: "MLB",
    matchup: "Dodgers vs Giants",
    pick: "Under 7.5",
    confidence: 70,
    odds: "+100",
    date: "2024-05-25",
    status: "won"
  }
];

const BetGenieDashboard = () => {
  const isLoggedIn = useAppSelector((state) => state.auth.isLoggedIn);
  const dispatch = useAppDispatch();

  if (!isLoggedIn) {
    // LOGGED OUT LANDING PAGE
    return (
      <div className="flex-1 bg-[#101624] px-4 md:px-8 py-16 flex flex-col items-center justify-center min-h-screen">
        <div className="max-w-2xl w-full flex flex-col items-center text-center mb-12">
          <h1 className="text-5xl font-extrabold text-primary mb-4 drop-shadow-lg">Unlock AI Sports Betting Edge</h1>
          <p className="text-lg text-[#a0aec0] mb-6">See why thousands trust Bet Genie for the sharpest, data-driven picks. Our AI has been <span className='text-gold font-bold'>crushing the books</span> with a <span className='text-green-400 font-bold'>72% win rate</span> over the last 2 weeks. Join now to get full access!</p>
          <button
            className="mt-2 px-10 py-4 bg-primary text-white rounded-xl font-bold text-2xl shadow-lg hover:bg-gold hover:text-[#232b3e] transition mb-2"
            onClick={() => dispatch(login())}
          >
            Join Now — It’s Free
          </button>
        </div>
        <div className="w-full max-w-3xl bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden mb-8">
          <div className="flex justify-between items-center px-8 py-4 border-b border-[#232b3e]">
            <h2 className="text-2xl font-bold text-primary tracking-wide">Latest Best Bets (Last 2 Weeks)</h2>
            <span className="text-green-400 font-semibold text-lg">Win Rate: 72%</span>
          </div>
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
                  <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Result</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#232b3e]">
                {latestPicks.map((pick) => (
                  <tr key={pick.id} className="hover:bg-[#232b3e]/30 transition-colors">
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm font-medium text-[#f5f6fa]">{pick.sport}</span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm font-medium text-[#f5f6fa]">{pick.matchup}</span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm font-bold text-green-400">{pick.pick}</span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm font-medium text-[#f5f6fa]">{pick.confidence}%</span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm font-medium text-primary">{pick.odds}</span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm text-[#a0aec0]">{pick.date}</span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      <span className="text-sm font-bold text-green-400">{pick.status === 'won' ? '✔️' : ''}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="text-[#a0aec0] text-sm max-w-xl text-center">Sign up now to unlock all AI picks, arbitrage, and personalized bet tracking. No credit card required!</div>
      </div>
    );
  }

  // LOGGED IN: Show sidebar and dashboard using DashboardLayout
  return (
    <DashboardLayout>
      <div className="bg-[#101624] px-4 md:px-8 py-8 w-full">
          {/* Hero Section */}
          <section className="w-full bg-gradient-to-r from-[#232b3e] to-[#181f32] py-10 px-8 rounded-2xl flex flex-col md:flex-row items-center justify-between mb-10 shadow-xl border border-[#232b3e]">
            <div className="flex flex-col gap-3">
              <h1 className="text-4xl font-extrabold text-primary mb-2 drop-shadow-lg">Today's Best AI Pick</h1>
              <div className="flex gap-8 text-xl text-[#f5f6fa] items-center">
                <div className="flex flex-col">
                  <span className="text-lg text-[#a0aec0]">Matchup</span>
                  <span className="font-bold text-gold text-2xl">{todayBestPick.matchup}</span>
                </div>
                <div className="flex flex-col">
                  <span className="text-lg text-[#a0aec0]">Pick</span>
                  <span className="font-bold text-green-400 text-2xl">{todayBestPick.pick}</span>
                </div>
                <div className="flex flex-col">
                  <span className="text-lg text-[#a0aec0]">Confidence</span>
                  <span className="font-bold text-blue-400 text-2xl">{todayBestPick.confidence}%</span>
                </div>
                <div className="flex flex-col">
                  <span className="text-lg text-[#a0aec0]">Odds</span>
                  <span className="font-bold text-primary text-2xl">{todayBestPick.odds}</span>
                </div>
                <div className="flex flex-col">
                  <span className="text-lg text-[#a0aec0]">Units</span>
                  <span className="font-bold text-gold text-2xl">{todayBestPick.units}u</span>
                </div>
              </div>
            </div>
            <div className="flex flex-col gap-4 mt-8 md:mt-0 items-end md:ml-16 min-w-[340px]">
              <div className="bg-[#181f32] rounded-2xl shadow-2xl px-8 py-6 border border-[#232b3e]">
                <div className="text-[#a0aec0] text-lg mb-1">Top Arbitrage Opportunity</div>
                <div className="flex gap-6 items-center">
                  <span className="font-bold text-gold text-lg">{topArb.event}</span>
                  <span className="text-green-400 font-bold">{topArb.bookA}</span>
                  <span className="text-blue-400 font-bold">{topArb.bookB}</span>
                  <span className="bg-gold text-[#232b3e] font-bold px-3 py-1 rounded-lg">{topArb.edge} edge</span>
                </div>
              </div>
            </div>
          </section>

          {/* Performance Summary */}
          <section className="mb-10">
            <h2 className="text-2xl font-bold text-primary mb-6 tracking-wide">Performance Summary</h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
              <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
                <div className="text-3xl font-bold text-gold mb-2 drop-shadow">{perfSummary.units}u</div>
                <div className="text-[#f5f6fa] text-lg">Units Up (30d)</div>
              </div>
              <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
                <div className="text-3xl font-bold text-green-400 mb-2 drop-shadow">{perfSummary.winRate}</div>
                <div className="text-[#f5f6fa] text-lg">Win Rate</div>
              </div>
              <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
                <div className="text-3xl font-bold text-blue-400 mb-2 drop-shadow">{perfSummary.streak}</div>
                <div className="text-[#f5f6fa] text-lg">Current Streak</div>
              </div>
              <div className="rounded-2xl shadow-lg border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
                <div className="text-3xl font-bold text-primary mb-2 drop-shadow">{perfSummary.roi}</div>
                <div className="text-[#f5f6fa] text-lg">ROI (30d)</div>
              </div>
            </div>
          </section>

          {/* Latest Picks Table */}
          <section className="mb-10">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-2xl font-bold text-primary tracking-wide">Latest Picks</h2>
              <a href="/aipicks" className="text-gold hover:text-primary text-sm font-semibold transition-colors">
                View All Picks →
              </a>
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
                      <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Date</th>
                      <th className="px-6 py-4 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#232b3e]">
                    {latestPicks.map((pick) => (
                      <tr key={pick.id} className="hover:bg-[#232b3e]/30 transition-colors">
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-medium text-[#f5f6fa]">{pick.sport}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-medium text-[#f5f6fa]">{pick.matchup}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-bold text-green-400">{pick.pick}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <div className="flex items-center gap-2">
                            <span className="text-sm font-medium text-[#f5f6fa]">{pick.confidence}%</span>
                            <div className="w-16 h-2 bg-[#232b3e] rounded-full overflow-hidden">
                              <div
                                className="h-2 bg-green-400 rounded-full"
                                style={{ width: `${pick.confidence}%` }}
                              />
                            </div>
                          </div>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm font-medium text-primary">{pick.odds}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span className="text-sm text-[#a0aec0]">{pick.date}</span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <button
                            onClick={() => {}}
                            className="bg-gold text-[#232b3e] px-3 py-1 rounded-lg text-xs font-semibold opacity-60 cursor-not-allowed"
                            disabled
                          >
                            Members Only
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* Quick Stats */}
          <section className="mb-10">
            <h2 className="text-2xl font-bold text-primary mb-6 tracking-wide">Quick Stats</h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
              {quickStats.map((stat, idx) => (
                <div key={idx} className="rounded-2xl shadow border border-[#232b3e] bg-[#181f32] p-6 flex flex-col items-center">
                  <div className="text-2xl font-bold text-gold mb-1">{stat.value}</div>
                  <div className="text-[#f5f6fa] text-base">{stat.label}</div>
                </div>
              ))}
            </div>
          </section>

          {/* Your Performance */}
          <section className="mb-10">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-2xl font-bold text-primary tracking-wide">Your Performance</h2>
              <a href="/yourbets" className="text-gold hover:text-primary text-sm font-semibold transition-colors">
                View Details →
              </a>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
              {userStats.map((stat, idx) => (
                <div key={idx} className="rounded-2xl shadow border border-[#232b3e] bg-gradient-to-br from-[#181f32] to-[#232b3e] p-6 flex flex-col items-center">
                  <div className="text-2xl font-bold text-gold mb-1">{stat.value}</div>
                  <div className="text-[#f5f6fa] text-base">{stat.label}</div>
                </div>
              ))}
            </div>
          </section>

          {/* Call to Action */}
          <section className="flex flex-col items-center justify-center mt-8 mb-10">
            <div className="flex gap-4 mb-4">
              <button className="px-8 py-4 bg-primary text-white rounded-xl font-bold text-xl shadow-lg hover:bg-gold hover:text-[#232b3e] transition">See Full AI Picks History</button>
              <a href="/yourbets" className="px-8 py-4 bg-[#181f32] text-gold border-2 border-gold rounded-xl font-bold text-xl shadow-lg hover:bg-gold hover:text-[#232b3e] transition">View Your Bets</a>
            </div>
            <span className="text-[#a0aec0] text-sm">Or <a href="/aipicks" className="text-gold underline hover:text-primary">view today's picks</a></span>
          </section>
        </div>
    </DashboardLayout>
  );
};

export default BetGenieDashboard;


