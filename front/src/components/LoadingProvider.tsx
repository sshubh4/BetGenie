"use client";

import React, { createContext, useContext, useState, ReactNode } from 'react';

const LoadingContext = createContext<{
  loading: boolean;
  setLoading: (val: boolean) => void;
}>({ loading: false, setLoading: () => {} });

export const useLoading = () => useContext(LoadingContext);

export const LoadingProvider = ({ children }: { children: ReactNode }) => {
  const [loading, setLoading] = useState(false);

  return (
    <LoadingContext.Provider value={{ loading, setLoading }}>
      {children}
      {loading && (
        <div className="fixed inset-0 z-[9999] flex items-center justify-center bg-black bg-opacity-40">
          <div className="animate-spin rounded-full h-20 w-20 border-t-4 border-b-4 border-primary border-solid"></div>
        </div>
      )}
    </LoadingContext.Provider>
  );
}; 