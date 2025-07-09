"use client";
import React from 'react';

const BetGenieDashboard = () => {
  return (
    <div className="flex flex-col min-h-screen bg-[#101624]">

      {/* ======== 2. Main Content ======== */}
      <main className="flex-1">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {/* 2.1. Hero / Summary Bar */}
          <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
            {/* Card: Total Matches Loaded */}
            <div className="bg-[#1a2135] rounded-lg shadow-xl p-4 flex items-center space-x-4 border border-[#232b3e]">
              <div className="text-2xl">📋</div>
              <div>
                <div className="text-sm font-medium text-[#a0aec0]">Total Matches Loaded</div>
                <div className="text-xl font-semibold text-white">128 matches across 5 sports</div>
              </div>
            </div>

            {/* Card: Current Arbitrage Opportunities */}
            <div className="bg-[#1a2135] rounded-lg shadow-xl p-4 flex items-center space-x-4 border border-[#232b3e]">
              <div className="text-2xl">⚡</div>
              <div>
                <div className="text-sm font-medium text-[#a0aec0]">Current Arbitrage Opportunities</div>
                <div className="text-xl font-semibold text-[#ebc480]">7 live opportunities</div>
              </div>
            </div>

            {/* Card: Avg. Odds Discrepancy */}
            <div className="bg-[#1a2135] rounded-lg shadow-xl p-4 flex items-center space-x-4 border border-[#232b3e]">
              <div className="text-2xl">%</div>
              <div>
                <div className="text-sm font-medium text-[#a0aec0]">Avg. Odds Discrepancy</div>
                <div className="text-xl font-semibold text-[#10b981]">2.3% average edge</div>
              </div>
            </div>

            {/* Card: Last Data Refresh */}
            <div className="bg-[#1a2135] rounded-lg shadow-xl p-4 flex items-center space-x-4 border border-[#232b3e]">
              <div className="text-2xl">🔄</div>
              <div>
                <div className="text-sm font-medium text-[#a0aec0]">Last Data Refresh</div>
                <div className="text-xl font-semibold text-white">Updated: 2 minutes ago</div>
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
            {/* 2.2. Filter Panel (Left Side) */}
            <aside className="lg:col-span-1 bg-[#1a2135] rounded-lg shadow-xl p-6 border border-[#232b3e]">
              <h2 className="text-lg font-semibold mb-4 text-white">Filter</h2>
              <div className="space-y-4">
                {/* Sport / Date Filters */}
                <div>
                  <label htmlFor="filter-date" className="block text-sm font-medium text-[#a0aec0]">
                    Date:
                  </label>
                  <select
                    id="filter-date"
                    name="filter-date"
                    className="mt-1 block w-full bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-md shadow-sm focus:ring-[#ebc480] focus:border-[#ebc480]"
                  >
                    <option value="today">Today</option>
                    <option value="this-week">This Week</option>
                    <option value="custom">Custom</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="filter-league" className="block text-sm font-medium text-[#a0aec0]">
                    League / Tournament:
                  </label>
                  <select
                    id="filter-league"
                    name="filter-league"
                    className="mt-1 block w-full bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-md shadow-sm focus:ring-[#ebc480] focus:border-[#ebc480]"
                  >
                    <option value="all">All</option>
                    <option value="nba">NBA</option>
                    <option value="nfl">NFL</option>
                    <option value="mlb">MLB</option>
                    <option value="soccer">Soccer</option>
                  </select>
                </div>

                {/* Bookmakers Checklist */}
                <div>
                  <div className="text-sm font-medium text-[#a0aec0] mb-2">Bookmakers to Compare:</div>
                  <div className="space-y-2">
                    <label className="flex items-center space-x-2">
                      <input type="checkbox" id="bookie-a" name="bookie-a" className="h-4 w-4 text-[#ebc480] border-[#232b3e] rounded bg-[#181f32] focus:ring-[#ebc480]" />
                      <span className="text-[#f5f6fa]">Bookie A</span>
                    </label>
                    <label className="flex items-center space-x-2">
                      <input type="checkbox" id="bookie-b" name="bookie-b" className="h-4 w-4 text-[#ebc480] border-[#232b3e] rounded bg-[#181f32] focus:ring-[#ebc480]" />
                      <span className="text-[#f5f6fa]">Bookie B</span>
                    </label>
                    <label className="flex items-center space-x-2">
                      <input type="checkbox" id="bookie-c" name="bookie-c" className="h-4 w-4 text-[#ebc480] border-[#232b3e] rounded bg-[#181f32] focus:ring-[#ebc480]" />
                      <span className="text-[#f5f6fa]">Bookie C</span>
                    </label>
                  </div>
                </div>

                {/* Odds Format */}
                <div>
                  <label htmlFor="odds-format" className="block text-sm font-medium text-[#a0aec0]">
                    Odds Format:
                  </label>
                  <select
                    id="odds-format"
                    name="odds-format"
                    className="mt-1 block w-full bg-[#181f32] text-[#f5f6fa] border border-[#232b3e] rounded-md shadow-sm focus:ring-[#ebc480] focus:border-[#ebc480]"
                  >
                    <option value="decimal">Decimal</option>
                    <option value="fractional">Fractional</option>
                    <option value="american">American</option>
                  </select>
                </div>

                {/* Auto‐Refresh Toggle */}
                <div className="flex items-center space-x-2">
                  <input
                    type="checkbox"
                    id="auto-refresh"
                    name="auto-refresh"
                    className="h-4 w-4 text-[#ebc480] border-[#232b3e] rounded bg-[#181f32] focus:ring-[#ebc480]"
                  />
                  <label htmlFor="auto-refresh" className="text-sm text-[#f5f6fa]">
                    Auto-refresh every 60s
                  </label>
                </div>
              </div>
            </aside>

            {/* 2.2. Live Matches Table (Right Side) */}
            <section className="lg:col-span-3 bg-[#1a2135] rounded-lg shadow-xl p-6 border border-[#232b3e]">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-xl font-semibold text-white">Live Matches Overview</h2>
                <button className="px-4 py-2 bg-[#ebc480] text-[#232b3e] rounded-md hover:bg-[#ebc480]/80 font-semibold">
                  Refresh Now
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-[#232b3e]">
                  <thead className="bg-[#181f32]">
                    <tr>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Time
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Matchup
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Bookie A Odds
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Bookie B Odds
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Discrepancy %
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Arb
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-[#a0aec0] uppercase tracking-wider">
                        Details
                      </th>
                    </tr>
                  </thead>
                  <tbody className="bg-[#1a2135] divide-y divide-[#232b3e]">
                    {/* Example Row 1 */}
                    <tr className="bg-[#10b981]/10 border-l-4 border-[#10b981]">
                      <td className="px-6 py-4 whitespace-nowrap text-white">06:30 PM</td>
                      <td className="px-6 py-4 whitespace-nowrap text-white">Lakers vs Celtics</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#10b981]/20 text-[#10b981] px-2 py-1 rounded text-sm font-medium">
                          LAL +3.5 (-110)
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#181f32] text-[#f5f6fa] px-2 py-1 rounded text-sm">
                          BOS -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#10b981]/20 text-[#10b981] px-2 py-1 rounded text-sm font-semibold">
                          2%
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-xl">⚡</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <a href="#" className="text-[#ebc480] hover:text-[#ebc480]/80">
                          →
                        </a>
                      </td>
                    </tr>

                    {/* Example Row 2 */}
                    <tr>
                      <td className="px-6 py-4 whitespace-nowrap text-white">07:00 PM</td>
                      <td className="px-6 py-4 whitespace-nowrap text-white">Bruins vs Rangers</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#181f32] text-[#f5f6fa] px-2 py-1 rounded text-sm">
                          ATL -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#181f32] text-[#f5f6fa] px-2 py-1 rounded text-sm">
                          SAC -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#ebc480]/20 text-[#ebc480] px-2 py-1 rounded text-sm">
                          3%
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-[#a0aec0]">–</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <a href="#" className="text-[#ebc480] hover:text-[#ebc480]/80">
                          →
                        </a>
                      </td>
                    </tr>

                    {/* Example Row 3 */}
                    <tr className="bg-[#10b981]/10 border-l-4 border-[#10b981]">
                      <td className="px-6 py-4 whitespace-nowrap text-white">07:10 PM</td>
                      <td className="px-6 py-4 whitespace-nowrap text-white">Astros vs Yankees</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#10b981]/20 text-[#10b981] px-2 py-1 rounded text-sm font-medium">
                          OKL -3.5 (-110)
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#181f32] text-[#f5f6fa] px-2 py-1 rounded text-sm">
                          BOZ -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-[#10b981]/20 text-[#10b981] px-2 py-1 rounded text-sm font-semibold">
                          5%
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-xl">⚡</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <a href="#" className="text-[#ebc480] hover:text-[#ebc480]/80">
                          →
                        </a>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {/* 2.3. Quick Arbitrage Summary (Charts) */}
          <section className="mt-8 grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-[#1a2135] rounded-lg shadow-xl p-4 border border-[#232b3e]">
              <h3 className="text-lg font-medium mb-2 text-white">Arbitrage Opportunities (Last 24h)</h3>
              {/* Placeholder div for sparkline */}
              <div id="chart-sparkline" className="h-32 bg-[#181f32] rounded border border-[#232b3e] flex items-center justify-center">
                <span className="text-[#a0aec0] text-sm">Chart placeholder</span>
              </div>
            </div>
            <div className="bg-[#1a2135] rounded-lg shadow-xl p-4 border border-[#232b3e]">
              <h3 className="text-lg font-medium mb-2 text-white">Distribution by Sport</h3>
              {/* Placeholder div for pie chart */}
              <div id="chart-pie" className="h-32 bg-[#181f32] rounded border border-[#232b3e] flex items-center justify-center">
                <span className="text-[#a0aec0] text-sm">Chart placeholder</span>
              </div>
            </div>
          </section>
        </div>
      </main>

      {/* ======== 3. Footer ======== */}
      <footer className="bg-[#1a2135] border-t border-[#232b3e]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 text-center text-sm text-[#a0aec0]">
          &copy; 2025 BetGenie. All rights reserved.
        </div>
      </footer>
    </div>
  );
};

export default BetGenieDashboard;


