"use client";
import React from 'react';
import { useAppSelector, useAppDispatch } from '@/store/hooks';
import { login } from '@/store/authSlice';
import DashboardLayout from './dashboard-layout';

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
      <div className="bg-[#101624] px-4 md:px-8 py-8 w-full space-y-12">
          {/* Hero Section */}
          <section className="w-full bg-gradient-to-br from-[#232b3e] via-[#181f32] to-[#101624] py-12 px-8 rounded-3xl flex flex-col md:flex-row items-center justify-between mb-12 shadow-2xl border border-[#232b3e]/70 gap-10 md:gap-0 ring-1 ring-primary/10">
            <div className="flex flex-col gap-8 md:gap-4">
              <h1 className="text-5xl font-extrabold text-gold mb-4 drop-shadow-xl tracking-tight">Today&apos;s Best AI Pick</h1>
              <div className="flex flex-wrap gap-8 text-xl text-[#f5f6fa] items-center">
                <div className="flex flex-col min-w-[140px]">
                  <span className="text-lg text-[#a0aec0] mb-1">Matchup</span>
                  <span className="font-bold text-gold text-2xl bg-[#232b3e] rounded-xl px-4 py-3 shadow-lg border border-gold/30">{todayBestPick.matchup}</span>
                </div>
                <div className="flex flex-col min-w-[140px]">
                  <span className="text-lg text-[#a0aec0] mb-1">Pick</span>
                  <span className="font-bold text-green-400 text-2xl bg-[#232b3e] rounded-xl px-4 py-3 shadow-lg border border-green-400/30">{todayBestPick.pick}</span>
                </div>
                <div className="flex flex-col min-w-[140px]">
                  <span className="text-lg text-[#a0aec0] mb-1">Confidence</span>
                  <span className="font-bold text-blue-400 text-2xl bg-[#232b3e] rounded-xl px-4 py-3 shadow-lg border border-blue-400/30">{todayBestPick.confidence}%</span>
                </div>
                <div className="flex flex-col min-w-[140px]">
                  <span className="text-lg text-[#a0aec0] mb-1">Odds</span>
                  <span className="font-bold text-primary text-2xl bg-[#232b3e] rounded-xl px-4 py-3 shadow-lg border border-primary/30">{todayBestPick.odds}</span>
                </div>
                <div className="flex flex-col min-w-[140px]">
                  <span className="text-lg text-[#a0aec0] mb-1">Units</span>
                  <span className="font-bold text-gold text-2xl bg-[#232b3e] rounded-xl px-4 py-3 shadow-lg border border-gold/30">{todayBestPick.units}u</span>
                </div>
              </div>
            </div>
            <div className="flex flex-col gap-6 mt-10 md:mt-0 items-end">
              <div className="bg-gradient-to-br from-[#232b3e] to-[#181f32] rounded-2xl shadow-xl px-8 py-7 border border-gold/30 w-full max-w-md">
                <div className="text-gold text-lg mb-3 font-bold tracking-wide flex items-center gap-2">
                  <svg className="w-5 h-5 text-gold/80" fill="currentColor" viewBox="0 0 24 24"><path d="M12 2l2.09 6.26L20 9.27l-5 3.64L16.18 20 12 16.77 7.82 20 9 12.91l-5-3.64 5.91-.01z"/></svg>
                  Top Arbitrage Opportunity
                </div>
                <div className="flex flex-col gap-2">
                  <span className="font-extrabold text-xl text-gold drop-shadow mb-1">{topArb.event}</span>
                  <div className="flex flex-wrap gap-4 items-center">
                    <span className="bg-green-400/20 text-green-400 font-bold px-3 py-1 rounded-md border border-green-400/30 text-base">{topArb.bookA}</span>
                    <span className="bg-blue-400/20 text-blue-400 font-bold px-3 py-1 rounded-md border border-blue-400/30 text-base">{topArb.bookB}</span>
                    <span className="inline-block bg-[#232b3e] text-gold font-bold px-5 py-1.5 rounded-xl shadow border border-gold/30 text-base">
                      {topArb.edge} edge
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Performance Summary */}
          <section className="mb-12">
            <h2 className="text-3xl font-bold text-primary mb-8 tracking-wide">Performance Summary</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-10">
              <div className="rounded-3xl shadow-2xl border border-gold/30 bg-gradient-to-br from-[#181f32] to-[#232b3e] p-10 flex flex-col items-center hover:scale-105 hover:shadow-gold/30 transition-transform duration-200 cursor-pointer group">
                <div className="text-4xl font-extrabold text-gold mb-3 drop-shadow group-hover:text-primary">{perfSummary.units}u</div>
                <div className="text-[#f5f6fa] text-lg font-medium">Units Up (30d)</div>
              </div>
              <div className="rounded-3xl shadow-2xl border border-green-400/30 bg-gradient-to-br from-[#181f32] to-[#232b3e] p-10 flex flex-col items-center hover:scale-105 hover:shadow-green-400/30 transition-transform duration-200 cursor-pointer group">
                <div className="text-4xl font-extrabold text-green-400 mb-3 drop-shadow group-hover:text-gold">{perfSummary.winRate}</div>
                <div className="text-[#f5f6fa] text-lg font-medium">Win Rate</div>
              </div>
              <div className="rounded-3xl shadow-2xl border border-blue-400/30 bg-gradient-to-br from-[#181f32] to-[#232b3e] p-10 flex flex-col items-center hover:scale-105 hover:shadow-blue-400/30 transition-transform duration-200 cursor-pointer group">
                <div className="text-4xl font-extrabold text-blue-400 mb-3 drop-shadow group-hover:text-gold">{perfSummary.streak}</div>
                <div className="text-[#f5f6fa] text-lg font-medium">Current Streak</div>
              </div>
              <div className="rounded-3xl shadow-2xl border border-primary/30 bg-gradient-to-br from-[#181f32] to-[#232b3e] p-10 flex flex-col items-center hover:scale-105 hover:shadow-primary/30 transition-transform duration-200 cursor-pointer group">
                <div className="text-4xl font-extrabold text-primary mb-3 drop-shadow group-hover:text-gold">{perfSummary.roi}</div>
                <div className="text-[#f5f6fa] text-lg font-medium">ROI (30d)</div>
              </div>
            </div>
          </section>

          {/* Latest Picks Table */}
          <section className="mb-12">
            <div className="flex justify-between items-center mb-8">
              <h2 className="text-3xl font-bold text-primary tracking-wide">Latest Picks</h2>
              <a href="/aipicks" className="text-gold hover:text-primary text-base font-semibold transition-colors">
                View All Picks →
              </a>
            </div>
            <div className="bg-gradient-to-br from-[#181f32] to-[#232b3e] rounded-3xl shadow-2xl border border-primary/20 overflow-hidden ring-1 ring-primary/10">
              <div className="overflow-x-auto">
                <table className="w-full min-w-[700px]">
                  <thead className="bg-[#232b3e]">
                    <tr>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Sport</th>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Matchup</th>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Pick</th>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Confidence</th>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Odds</th>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Date</th>
                      <th className="px-6 py-5 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#232b3e]">
                    {latestPicks.map((pick) => (
                      <tr key={pick.id} className="hover:bg-[#232b3e]/40 transition-colors">
                        <td className="px-6 py-5 whitespace-nowrap">
                          <span className="text-sm font-medium text-[#f5f6fa]">{pick.sport}</span>
                        </td>
                        <td className="px-6 py-5 whitespace-nowrap">
                          <span className="text-sm font-medium text-[#f5f6fa]">{pick.matchup}</span>
                        </td>
                        <td className="px-6 py-5 whitespace-nowrap">
                          <span className="text-sm font-bold text-green-400">{pick.pick}</span>
                        </td>
                        <td className="px-6 py-5 whitespace-nowrap">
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
                        <td className="px-6 py-5 whitespace-nowrap">
                          <span className="text-sm font-medium text-primary">{pick.odds}</span>
                        </td>
                        <td className="px-6 py-5 whitespace-nowrap">
                          <span className="text-sm text-[#a0aec0]">{pick.date}</span>
                        </td>
                        <td className="px-6 py-5 whitespace-nowrap">
                          <button
                            onClick={() => {}}
                            className="bg-gold text-[#232b3e] px-3 py-1 rounded-lg text-xs font-semibold opacity-60 cursor-not-allowed shadow-md"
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
          <section className="mb-12">
            <h2 className="text-3xl font-bold text-primary mb-8 tracking-wide">Quick Stats</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-10">
              {quickStats.map((stat, idx) => (
                <div key={idx} className="rounded-3xl shadow-2xl border border-gold/30 bg-gradient-to-br from-[#181f32] to-[#232b3e] p-10 flex flex-col items-center hover:scale-105 hover:shadow-gold/30 transition-transform duration-200 cursor-pointer group">
                  <div className="text-3xl font-extrabold text-gold mb-2 group-hover:text-primary">{stat.value}</div>
                  <div className="text-[#f5f6fa] text-lg font-medium">{stat.label}</div>
                </div>
              ))}
            </div>
          </section>

          {/* Your Performance */}
          <section className="mb-12">
            <div className="flex justify-between items-center mb-8">
              <h2 className="text-3xl font-bold text-primary tracking-wide">Your Performance</h2>
              <a href="/yourbets" className="text-gold hover:text-primary text-base font-semibold transition-colors">
                View Details →
              </a>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-10">
              {userStats.map((stat, idx) => (
                <div key={idx} className="rounded-3xl shadow-2xl border border-blue-400/30 bg-gradient-to-br from-[#181f32] to-[#232b3e] p-10 flex flex-col items-center hover:scale-105 hover:shadow-blue-400/30 transition-transform duration-200 cursor-pointer group">
                  <div className="text-3xl font-extrabold text-gold mb-2 group-hover:text-primary">{stat.value}</div>
                  <div className="text-[#f5f6fa] text-lg font-medium">{stat.label}</div>
                </div>
              ))}
            </div>
          </section>

          {/* Call to Action */}
          <section className="flex flex-col items-center justify-center mt-8 mb-10">
            <div className="flex flex-col md:flex-row gap-4 mb-4 w-full md:w-auto">
              <button className="px-8 py-4 bg-gradient-to-r from-primary to-gold text-white rounded-2xl font-bold text-xl shadow-xl hover:bg-gold hover:text-[#232b3e] transition-all duration-200">See Full AI Picks History</button>
              <a href="/yourbets" className="px-8 py-4 bg-[#181f32] text-gold border-2 border-gold rounded-2xl font-bold text-xl shadow-xl hover:bg-gold hover:text-[#232b3e] transition-all duration-200">View Your Bets</a>
            </div>
            <span className="text-[#a0aec0] text-lg mt-2">Or <a href="/aipicks" className="text-gold underline hover:text-primary">view today&apos;s picks</a></span>
          </section>
        </div>
    </DashboardLayout>
  );
};

export default BetGenieDashboard;

