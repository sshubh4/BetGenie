// ErrorsHistoryPage.jsx
"use client";
import React from 'react';
import DashboardLayout from '../dashboard-layout';

const Discrepancies = () => {
  const current_columns = [
    "Bet Name",
    "Odds",
    "SportsBook",
    "Error Explained"
  ]
  const history_columns = [
    "Bet Name",
    "Date",
    "W/L",
    "Odds",
    "SportsBook",
    "Error Explained"
  ]

  // Mock data for current discrepancies
  const currentDiscrepancies = [
    {
      id: 1,
      betName: "Lakers -3.5",
      odds: "+110",
      sportsbook: "DraftKings",
      error: "Odds discrepancy detected"
    },
    {
      id: 2,
      betName: "Celtics +2.5",
      odds: "+105",
      sportsbook: "FanDuel",
      error: "Line movement detected"
    }
  ];

  // Mock data for history
  const historyDiscrepancies = [
    {
      id: 1,
      betName: "Celtics +2.5",
      date: "2024-01-15",
      result: "W",
      odds: "+105",
      sportsbook: "FanDuel",
      error: "Line movement detected"
    },
    {
      id: 2,
      betName: "Warriors -1.5",
      date: "2024-01-14",
      result: "L",
      odds: "-110",
      sportsbook: "BetMGM",
      error: "Odds discrepancy detected"
    }
  ];

  const formatDate = (dateString: string) => {
    const date = new Date(dateString);
    return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  };

  return (
    <DashboardLayout>
      <div className="bg-[#101624] px-4 md:px-8 py-4 md:py-8 w-full">
        <h1 className="text-2xl md:text-4xl font-extrabold text-primary mb-6">Discrepancies</h1>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 md:gap-8">
          {/* Current Discrepancies */}
          <div className="space-y-4">
            <h2 className="text-xl md:text-2xl font-semibold text-[#f5f6fa]">Today&apos;s Discrepancies</h2>
            
            {/* Mobile Cards View */}
            <div className="lg:hidden space-y-3">
              {currentDiscrepancies.length === 0 ? (
                <div className="text-center py-8 bg-[#181f32] rounded-xl border border-[#232b3e]">
                  <div className="text-4xl mb-4">🔍</div>
                  <h3 className="text-lg font-semibold text-[#f5f6fa] mb-2">No discrepancies found</h3>
                  <p className="text-[#a0aec0]">All odds are currently aligned across sportsbooks.</p>
                </div>
              ) : (
                currentDiscrepancies.map((item) => (
                  <div key={item.id} className="bg-[#181f32] rounded-xl shadow-lg border border-[#232b3e] p-4">
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-sm font-bold text-[#f5f6fa]">{item.betName}</span>
                      <span className="text-sm font-medium text-blue-300">{item.odds}</span>
                    </div>
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-xs text-[#a0aec0]">{item.sportsbook}</span>
                    </div>
                    <div className="text-xs text-[#a0aec0]">{item.error}</div>
                  </div>
                ))
              )}
            </div>

            {/* Desktop Table View */}
            <div className="hidden lg:block bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead className="bg-[#232b3e]">
                    <tr>
                      {current_columns.map((text, index) => (
                        <th key={index} className="px-6 py-3 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">
                          {text}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#232b3e]">
                    {currentDiscrepancies.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="px-6 py-8 text-center text-[#8a8a8a]">
                          No discrepancies found
                        </td>
                      </tr>
                    ) : (
                      currentDiscrepancies.map((item) => (
                        <tr key={item.id} className="hover:bg-[#232b3e]/30 transition-colors">
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#f5f6fa]">
                            {item.betName}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {item.odds}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {item.sportsbook}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {item.error}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* History Records */}
          <div className="space-y-4">
            <h2 className="text-xl md:text-2xl font-semibold text-[#f5f6fa]">History Records</h2>
            
            {/* Mobile Cards View */}
            <div className="lg:hidden space-y-3">
              {historyDiscrepancies.length === 0 ? (
                <div className="text-center py-8 bg-[#181f32] rounded-xl border border-[#232b3e]">
                  <div className="text-4xl mb-4">📊</div>
                  <h3 className="text-lg font-semibold text-[#f5f6fa] mb-2">No history records</h3>
                  <p className="text-[#a0aec0]">Historical discrepancy data will appear here.</p>
                </div>
              ) : (
                historyDiscrepancies.map((item) => (
                  <div key={item.id} className="bg-[#181f32] rounded-xl shadow-lg border border-[#232b3e] p-4">
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-sm font-bold text-[#f5f6fa]">{item.betName}</span>
                      <span className={`text-xs font-semibold px-2 py-1 rounded-full ${
                        item.result === 'W' ? 'bg-green-400/20 text-green-400 border border-green-400/30' : 
                        item.result === 'L' ? 'bg-red-400/20 text-red-400 border border-red-400/30' : 
                        'bg-gray-400/20 text-gray-400 border border-gray-400/30'
                      }`}>
                        {item.result}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 mb-2">
                      <div>
                        <div className="text-xs text-[#a0aec0] mb-1">Date</div>
                        <span className="text-sm text-[#f5f6fa]">{formatDate(item.date)}</span>
                      </div>
                      <div>
                        <div className="text-xs text-[#a0aec0] mb-1">Odds</div>
                        <span className="text-sm text-blue-300">{item.odds}</span>
                      </div>
                    </div>
                    <div className="mb-2">
                      <div className="text-xs text-[#a0aec0] mb-1">Sportsbook</div>
                      <span className="text-sm text-[#f5f6fa]">{item.sportsbook}</span>
                    </div>
                    <div className="text-xs text-[#a0aec0]">{item.error}</div>
                  </div>
                ))
              )}
            </div>

            {/* Desktop Table View */}
            <div className="hidden lg:block bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead className="bg-[#232b3e]">
                    <tr>
                      {history_columns.map((text, index) => (
                        <th key={index} className="px-6 py-3 text-left text-xs font-semibold text-[#a0aec0] uppercase tracking-wider">
                          {text}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#232b3e]">
                    {historyDiscrepancies.length === 0 ? (
                      <tr>
                        <td colSpan={6} className="px-6 py-8 text-center text-[#8a8a8a]">
                          No history records
                        </td>
                      </tr>
                    ) : (
                      historyDiscrepancies.map((item) => (
                        <tr key={item.id} className="hover:bg-[#232b3e]/30 transition-colors">
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#f5f6fa]">
                            {item.betName}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {formatDate(item.date)}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap">
                            <span className={`inline-flex px-2 py-1 text-xs font-semibold rounded-full ${
                              item.result === 'W' ? 'bg-green-400/20 text-green-400 border border-green-400/30' : 
                              item.result === 'L' ? 'bg-red-400/20 text-red-400 border border-red-400/30' : 
                              'bg-gray-400/20 text-gray-400 border border-gray-400/30'
                            }`}>
                              {item.result}
                            </span>
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {item.odds}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {item.sportsbook}
                          </td>
                          <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                            {item.error}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
};

export default Discrepancies;
