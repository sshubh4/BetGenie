// src/store/store.ts
import { configureStore } from '@reduxjs/toolkit';
import { createWrapper } from 'next-redux-wrapper';
import modalReducer from './modalSlice';
import authReducer from './authSlice';
import betsReducer from './betsSlice';

export const makeStore = () => 
  configureStore({
    reducer: {
      modal: modalReducer,
      auth: authReducer,
      bets: betsReducer,
      // Add other reducers here as needed
    },
    devTools: process.env.NODE_ENV !== 'production',
  });

export type AppStore = ReturnType<typeof makeStore>;
export type RootState = ReturnType<AppStore['getState']>;
export type AppDispatch = AppStore['dispatch'];

export const wrapper = createWrapper<AppStore>(makeStore, { debug: process.env.NODE_ENV !== 'production' });
