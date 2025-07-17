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

  return (
    <DashboardLayout>
      <div className="bg-[#101624] px-4 md:px-8 py-8 w-full">
        <h1 className="text-4xl font-extrabold text-primary mb-6">Discrepancies</h1>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Errors AI Found Table */}
          <div className="bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden">
            <h2 className="px-6 py-4 text-xl font-semibold text-[#f5f6fa] border-b border-[#232b3e]">Today's Discrepancies</h2>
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
                  {/* Example row; replace with your own */}
                  <tr className="hover:bg-[#232b3e]/30 transition-colors">
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#f5f6fa]">
                      Lakers -3.5
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      +110
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      DraftKings
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      Odds discrepancy detected
                    </td>
                  </tr>
                  {/* Add more rows here */}
                </tbody>
              </table>
            </div>
          </div>

          {/* History Table */}
          <div className="bg-[#181f32] rounded-2xl shadow-lg border border-[#232b3e] overflow-hidden">
            <h2 className="px-6 py-4 text-xl font-semibold text-[#f5f6fa] border-b border-[#232b3e]">History Records</h2>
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
                  {/* Example row; replace with your own */}
                  <tr className="hover:bg-[#232b3e]/30 transition-colors">
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#f5f6fa]">
                      Celtics +2.5
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      2024-01-15
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-green-400">
                      W
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      +105
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      FanDuel
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                      Line movement detected
                    </td>
                  </tr>
                  {/* Add more rows here */}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
};

export default Discrepancies;
