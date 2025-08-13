// src/store/useModalStore.ts
"use client";

import { create } from 'zustand';
import { useEffect, useRef, useState } from 'react';
import { shallow } from 'zustand/shallow';

export type ModalType = "" | "login" | "signup" | "profile" | "notifications" | "settings";
// ↳ Add more string literals here as you create more modal variants.

interface ModalState {
  modalType: ModalType;
  payload: any;                // optional data you might pass into some modals
  openModal: (type: ModalType, payload?: any) => void;
  closeModal: () => void;
}

// Create a store with server-side rendering support
export const modalStore = create<ModalState>((set) => ({
  modalType: "",
  payload: null,
  openModal: (type: ModalType, payload = null) =>
    set(() => ({
      modalType: type,
      payload,
    })),
  closeModal: () =>
    set(() => ({
      modalType: "",
      payload: null,
    })),
}));

// Cache for server-side rendering
let serverSnapshot: ModalState | null = null;

// For use in React components
export function useModalStore<T>(
  selector: (state: ModalState) => T,
  equalityFn: (a: T, b: T) => boolean = shallow
): T {
  // On the server, always return the same snapshot
  if (typeof window === 'undefined') {
    if (!serverSnapshot) {
      serverSnapshot = modalStore.getState();
    }
    return selector(serverSnapshot);
  }
  
  // Use refs to avoid unnecessary re-renders
  const selectorRef = useRef(selector);
  const equalityFnRef = useRef(equalityFn);
  
  // Get initial state
  const initialState = selector(modalStore.getState());
  const [state, setState] = useState<T>(initialState);
  
  // Update refs when inputs change
  useEffect(() => {
    selectorRef.current = selector;
    equalityFnRef.current = equalityFn;
  }, [selector, equalityFn]);
  
  // Subscribe to store changes
  useEffect(() => {
    let currentState = selectorRef.current(modalStore.getState());
    
    const unsubscribe = modalStore.subscribe((storeState) => {
      const nextState = selectorRef.current(storeState);
      if (!equalityFnRef.current(currentState, nextState)) {
        currentState = nextState;
        setState(nextState);
      }
    });
    
    return unsubscribe;
  }, []);
  
  return state;
}
