// ErrorsHistoryPage.jsx
"use client";
import React, { useEffect, useState } from 'react';
import DashboardLayout from '../dashboard-layout';

interface Discrepancy {
  id?: number;
  event: string;
  bookA: string;
  bookAOdds: string;
  bookB: string;
  bookBOdds: string;
  edge: string;
}

const Discrepancies = () => {
  const [discrepancies, setDiscrepancies] = useState<Discrepancy[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Fetch discrepancies from backend
  useEffect(() => {
    const fetchDiscrepancies = async () => {
      try {
        setLoading(true);
        const response = await fetch('http://localhost:8080/discrepancies');
        
        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Transform backend data to match frontend interface
        const transformedDiscrepancies = data.map((disc: any, index: number) => ({
          id: index + 1,
          event: disc.event || 'Unknown Event',
          bookA: disc.bookA || 'BookA',
          bookAOdds: disc.bookAOdds || '+100',
          bookB: disc.bookB || 'BookB', 
          bookBOdds: disc.bookBOdds || '+100',
          edge: disc.edge || '0%'
        }));
        
        setDiscrepancies(transformedDiscrepancies);
        setError(null);
      } catch (err) {
        console.error('Error fetching discrepancies:', err);
        setError('Failed to load discrepancies. Please try again later.');
        setDiscrepancies([]);
      } finally {
        setLoading(false);
      }
    };

    fetchDiscrepancies();
  }, []);
  const current_columns = [
    "Event",
    "Book A",
    "Book A Odds", 
    "Book B",
    "Book B Odds",
    "Edge %"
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
                  {loading ? (
                    <tr>
                      <td colSpan={6} className="px-6 py-8 text-center text-[#8a8a8a]">
                        Loading discrepancies...
                      </td>
                    </tr>
                  ) : error ? (
                    <tr>
                      <td colSpan={6} className="px-6 py-8 text-center text-red-400">
                        {error}
                      </td>
                    </tr>
                  ) : discrepancies.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-6 py-8 text-center text-[#8a8a8a]">
                        No discrepancies found.
                      </td>
                    </tr>
                  ) : (
                    discrepancies.map((disc) => (
                      <tr key={disc.id} className="hover:bg-[#232b3e]/30 transition-colors">
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-[#f5f6fa]">
                          {disc.event}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                          {disc.bookA}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                          {disc.bookAOdds}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                          {disc.bookB}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-[#a0aec0]">
                          {disc.bookBOdds}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-green-400 font-semibold">
                          {disc.edge}
                        </td>
                      </tr>
                    ))
                  )}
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
