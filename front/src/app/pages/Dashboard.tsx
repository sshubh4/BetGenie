"use client";
import React from 'react';

const BetGenieDashboard = () => {
  return (
    <div className="flex flex-col min-h-screen bg-gray-100 text-gray-800">
      {/* ======== 1. Global Navigation (Header) ======== */}
      <header className="bg-white shadow">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex items-center justify-between h-16">
          {/* Logo / Brand Name */}
          <a href="#" className="flex items-center space-x-2">
            {/* Replace with <img src={logo} alt="BetGenie" className="h-8 w-auto" /> if you have a logo */}
            <span className="text-2xl font-extrabold text-indigo-600">BetGenie</span>
          </a>

          {/* Primary Nav Links */}
          <nav className="hidden md:flex space-x-8">
            <a href="#" className="text-gray-700 hover:text-indigo-600">
              Dashboard
            </a>
            <a href="#" className="text-gray-700 hover:text-indigo-600">
              Matches
            </a>
            <a href="#" className="text-gray-700 hover:text-indigo-600">
              Arbitrage Finder
            </a>
            <a href="#" className="text-gray-700 hover:text-indigo-600">
              Historical Trends
            </a>
            <a href="#" className="text-gray-700 hover:text-indigo-600 flex items-center">
              Account <span className="ml-1">▾</span>
            </a>
          </nav>

          {/* Optional Right‐Side Icons */}
          <div className="flex items-center space-x-4">
            <button aria-label="Notifications" className="text-gray-600 hover:text-indigo-600">
              🔔
            </button>
            <button aria-label="Settings" className="text-gray-600 hover:text-indigo-600">
              ⚙️
            </button>
            <button aria-label="Mini Stats" className="text-gray-600 hover:text-indigo-600">
              📊
            </button>
          </div>
        </div>
      </header>

      {/* ======== 2. Main Content ======== */}
      <main className="flex-1">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {/* 2.1. Hero / Summary Bar */}
          <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
            {/* Card: Total Matches Loaded */}
            <div className="bg-white rounded-lg shadow p-4 flex items-center space-x-4">
              <div className="text-2xl">📋</div>
              <div>
                <div className="text-sm font-medium text-gray-500">Total Matches Loaded</div>
                <div className="text-xl font-semibold">128 matches across 5 sports</div>
              </div>
            </div>

            {/* Card: Current Arbitrage Opportunities */}
            <div className="bg-white rounded-lg shadow p-4 flex items-center space-x-4">
              <div className="text-2xl">⚡</div>
              <div>
                <div className="text-sm font-medium text-gray-500">Current Arbitrage Opportunities</div>
                <div className="text-xl font-semibold">7 live opportunities</div>
              </div>
            </div>

            {/* Card: Avg. Odds Discrepancy */}
            <div className="bg-white rounded-lg shadow p-4 flex items-center space-x-4">
              <div className="text-2xl">%</div>
              <div>
                <div className="text-sm font-medium text-gray-500">Avg. Odds Discrepancy</div>
                <div className="text-xl font-semibold">2.3% average edge</div>
              </div>
            </div>

            {/* Card: Last Data Refresh */}
            <div className="bg-white rounded-lg shadow p-4 flex items-center space-x-4">
              <div className="text-2xl">🔄</div>
              <div>
                <div className="text-sm font-medium text-gray-500">Last Data Refresh</div>
                <div className="text-xl font-semibold">Updated: 2 minutes ago</div>
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
            {/* 2.2. Filter Panel (Left Side) */}
            <aside className="lg:col-span-1 bg-white rounded-lg shadow p-6">
              <h2 className="text-lg font-semibold mb-4">Filter</h2>
              <div className="space-y-4">
                {/* Sport / Date Filters */}
                <div>
                  <label htmlFor="filter-date" className="block text-sm font-medium text-gray-700">
                    Date:
                  </label>
                  <select
                    id="filter-date"
                    name="filter-date"
                    className="mt-1 block w-full border-gray-300 rounded-md shadow-sm focus:ring-indigo-500 focus:border-indigo-500"
                  >
                    <option value="today">Today</option>
                    <option value="this-week">This Week</option>
                    <option value="custom">Custom</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="filter-league" className="block text-sm font-medium text-gray-700">
                    League / Tournament:
                  </label>
                  <select
                    id="filter-league"
                    name="filter-league"
                    className="mt-1 block w-full border-gray-300 rounded-md shadow-sm focus:ring-indigo-500 focus:border-indigo-500"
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
                  <div className="text-sm font-medium text-gray-700 mb-2">Bookmakers to Compare:</div>
                  <div className="space-y-2">
                    <label className="flex items-center space-x-2">
                      <input type="checkbox" id="bookie-a" name="bookie-a" className="h-4 w-4 text-indigo-600 border-gray-300 rounded" />
                      <span>Bookie A</span>
                    </label>
                    <label className="flex items-center space-x-2">
                      <input type="checkbox" id="bookie-b" name="bookie-b" className="h-4 w-4 text-indigo-600 border-gray-300 rounded" />
                      <span>Bookie B</span>
                    </label>
                    <label className="flex items-center space-x-2">
                      <input type="checkbox" id="bookie-c" name="bookie-c" className="h-4 w-4 text-indigo-600 border-gray-300 rounded" />
                      <span>Bookie C</span>
                    </label>
                  </div>
                </div>

                {/* Odds Format */}
                <div>
                  <label htmlFor="odds-format" className="block text-sm font-medium text-gray-700">
                    Odds Format:
                  </label>
                  <select
                    id="odds-format"
                    name="odds-format"
                    className="mt-1 block w-full border-gray-300 rounded-md shadow-sm focus:ring-indigo-500 focus:border-indigo-500"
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
                    className="h-4 w-4 text-indigo-600 border-gray-300 rounded"
                  />
                  <label htmlFor="auto-refresh" className="text-sm text-gray-700">
                    Auto-refresh every 60s
                  </label>
                </div>
              </div>
            </aside>

            {/* 2.2. Live Matches Table (Right Side) */}
            <section className="lg:col-span-3 bg-white rounded-lg shadow p-6">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-xl font-semibold">Live Matches Overview</h2>
                <button className="px-4 py-2 bg-indigo-600 text-white rounded-md hover:bg-indigo-700">
                  Refresh Now
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-gray-200">
                  <thead className="bg-gray-50">
                    <tr>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Time
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Matchup
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Bookie A Odds
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Bookie B Odds
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Discrepancy %
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Arb
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Details
                      </th>
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-200">
                    {/* Example Row 1 */}
                    <tr className="bg-green-50">
                      <td className="px-6 py-4 whitespace-nowrap">06:30 PM</td>
                      <td className="px-6 py-4 whitespace-nowrap">Lakers vs Celtics</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-green-100 text-green-800 px-2 py-1 rounded text-sm">
                          LAL +3.5 (-110)
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-gray-100 text-gray-800 px-2 py-1 rounded text-sm">
                          BOS -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-green-200 text-green-800 px-2 py-1 rounded text-sm">
                          2%
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-xl">⚡</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <a href="#" className="text-indigo-600 hover:text-indigo-800">
                          →
                        </a>
                      </td>
                    </tr>

                    {/* Example Row 2 */}
                    <tr>
                      <td className="px-6 py-4 whitespace-nowrap">07:00 PM</td>
                      <td className="px-6 py-4 whitespace-nowrap">Bruins vs Rangers</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-gray-100 text-gray-800 px-2 py-1 rounded text-sm">
                          ATL -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-green-100 text-green-800 px-2 py-1 rounded text-sm">
                          SAC -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-yellow-100 text-yellow-800 px-2 py-1 rounded text-sm">
                          3%
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-gray-400">–</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <a href="#" className="text-indigo-600 hover:text-indigo-800">
                          →
                        </a>
                      </td>
                    </tr>

                    {/* Example Row 3 */}
                    <tr className="bg-green-50">
                      <td className="px-6 py-4 whitespace-nowrap">07:10 PM</td>
                      <td className="px-6 py-4 whitespace-nowrap">Astros vs Yankees</td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-green-100 text-green-800 px-2 py-1 rounded text-sm">
                          OKL -3.5 (-110)
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-gray-100 text-gray-800 px-2 py-1 rounded text-sm">
                          BOZ -110
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="inline-block bg-green-200 text-green-800 px-2 py-1 rounded text-sm">
                          5%
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-xl">⚡</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <a href="#" className="text-indigo-600 hover:text-indigo-800">
                          →
                        </a>
                      </td>
                    </tr>
                    {/* …more rows */}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {/* 2.3. Quick Arbitrage Summary (Charts) */}
          <section className="mt-8 grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white rounded-lg shadow p-4">
              <h3 className="text-lg font-medium mb-2">Arbitrage Opportunities (Last 24h)</h3>
              {/* Placeholder div for sparkline */}
              <div id="chart-sparkline" className="h-32 bg-gray-50 rounded"></div>
            </div>
            <div className="bg-white rounded-lg shadow p-4">
              <h3 className="text-lg font-medium mb-2">Distribution by Sport</h3>
              {/* Placeholder div for pie chart */}
              <div id="chart-pie" className="h-32 bg-gray-50 rounded"></div>
            </div>
          </section>
        </div>
      </main>

      {/* ======== 3. Footer ======== */}
      <footer className="bg-white border-t">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 text-center text-sm text-gray-500">
          &copy; 2025 BetGenie. All rights reserved.
        </div>
      </footer>
    </div>
  );
};

export default BetGenieDashboard;
