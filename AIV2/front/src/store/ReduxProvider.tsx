// src/store/ReduxProvider.tsx
"use client";

import { ReactNode } from 'react';
import { Provider } from 'react-redux';
import { makeStore } from './store';

// Create a client-side store
const store = makeStore();

export function ReduxProvider({ children }: { children: ReactNode }) {
  return <Provider store={store}>{children}</Provider>;
}
