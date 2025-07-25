// src/store/betsSlice.ts
import { createSlice, PayloadAction } from '@reduxjs/toolkit';
import { RootState } from './store';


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


interface BetsState {
  bets: Bet[];
}

const initialState: BetsState = {
  bets: [],
};

export const betsSlice = createSlice({
  name: 'bets',
  initialState,
  reducers: {

    addBet: (state, action: PayloadAction<Bet>) => {

      const exists = state.bets.some(bet => bet.id === action.payload.id && bet.source === action.payload.source);
      if (!exists) {
        const newBet = {
          ...action.payload,
          status: 'pending' as const,
          units: 1,
          profit: 0,
        };
        state.bets.push(newBet);
      }
    },
    
    removeBet: (state, action: PayloadAction<{ id: number, source: string }>) => {
      state.bets = state.bets.filter(
        bet => !(bet.id === action.payload.id && bet.source === action.payload.source)
      );
    },
  },
});


export const { addBet, removeBet } = betsSlice.actions;


export const selectBets = (state: RootState) => state.bets.bets;
export const selectIsBetAdded = (id: number, source: string) => 
  (state: RootState) => state.bets.bets.some(bet => bet.id === id && bet.source === source);


export default betsSlice.reducer;