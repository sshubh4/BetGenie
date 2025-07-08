"use client";

import { ReactNode, useEffect, useRef } from 'react';
import { modalStore } from './useModalStore';

/**
 * StoreProvider initializes all Zustand stores on the client side
 * to prevent server/client hydration issues and infinite loops.
 */
export function StoreProvider({ children }: { children: ReactNode }) {
  // Use refs to ensure we only initialize stores once
  const initialized = useRef(false);
  
  useEffect(() => {
    if (!initialized.current) {
      // Initialize all stores here
      modalStore.getState();
      
      // Mark as initialized
      initialized.current = true;
    }
  }, []);
  
  return <>{children}</>;
}
