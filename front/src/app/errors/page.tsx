// ErrorsHistoryPage.jsx
"use client";
import React from 'react';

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
    <div className=" min-h-200 flex flex-col items-center pt-10 px-4 overflow-y-hidden">
      <h1 className="text-3xl text-black font-semibold mb-6">Discrepancies</h1>

      <div className="w-[80%] flex flex-col md:flex-row md:space-x-8 space-y-8 md:space-y-0 justify-center min-h-200">
        {/* Errors AI Found Table */}
        
        <div className="flex-1 bg-white shadow rounded-lg overflow-x-auto">
          <h2 className="px-6 py-4 text-xl font-medium text-gray-700">Todays Discrepancy's</h2>
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-100">
              <tr>
                {current_columns.map((text) => (
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  {text}
                  </th>

                ))}
              </tr>
            </thead>
            <tbody className="bg-white divide-y divide-gray-200">
              {/* Example row; replace with your own */}
              <tr>
                <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">
                  Error A
                </td>
                <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                  Description for error A
                </td>
                <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                  Line 12
                </td>
              </tr>
              {/* Add more rows here */}
            </tbody>
          </table>
        </div>

        {/* History Table */}
        <div className="flex-1 bg-white shadow rounded-lg overflow-x-auto">
          <h2 className="px-6 py-4 text-xl font-medium text-gray-700">History Records</h2>
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-100">
              <tr>
                 {history_columns.map((text) => (
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  {text}
                  </th>

                ))}
              </tr>
            </thead>
            <tbody className="bg-white divide-y divide-gray-200">
              {/* Example row; replace with your own */}
              <tr>
                <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">
                  2025-06-01
                </td>
                <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                  Fixed bug in component
                </td>
                <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                  Jordan
                </td>
              </tr>
              {/* Add more rows here */}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

export default Discrepancies;
