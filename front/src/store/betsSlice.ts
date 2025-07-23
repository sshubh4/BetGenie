// src/store/betsSlice.ts
import { createSlice, PayloadAction } from '@reduxjs/toolkit';
import { RootState } from './store';

// Define the structure of a bet
export interface Bet {
  id: number;
  sport: string;
  title?: string;
  matchup?: string;
  prediction?: string;
  pick?: string;
  confidence: number;
  odds: number;
  date: string;
  status?: 'pending' | 'won' | 'lost' | 'push';
  units?: number;
  result?: string;
  profit?: number;
  source: 'aipicks' | 'safepicks';
}

// Define the structure of the bets state
interface BetsState {
  bets: Bet[];
}

// Define the initial state
const initialState: BetsState = {
  bets: [],
};

// Create the bets slice
export const betsSlice = createSlice({
  name: 'bets',
  initialState,
  reducers: {
    // Add a bet to the user's bets
    addBet: (state, action: PayloadAction<Bet>) => {
      // Check if the bet already exists
      const exists = state.bets.some(bet => bet.id === action.payload.id && bet.source === action.payload.source);
      if (!exists) {
        // Add default values for yourbets page
        const newBet = {
          ...action.payload,
          status: 'pending' as const,
          units: 1,
          profit: 0,
        };
        state.bets.push(newBet);
      }
    },
    // Remove a bet from the user's bets
    removeBet: (state, action: PayloadAction<{ id: number, source: string }>) => {
      state.bets = state.bets.filter(
        bet => !(bet.id === action.payload.id && bet.source === action.payload.source)
      );
    },
  },
});

// Export the actions
export const { addBet, removeBet } = betsSlice.actions;

// Export selectors
export const selectBets = (state: RootState) => state.bets.bets;
export const selectIsBetAdded = (id: number, source: string) => 
  (state: RootState) => state.bets.bets.some(bet => bet.id === id && bet.source === source);

// Export the reducer
export default betsSlice.reducer;