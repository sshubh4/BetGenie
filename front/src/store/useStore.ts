// src/store/useStore.ts
"use client";

import { useEffect, useRef, useState } from "react";
import { StoreApi, UseBoundStore } from "zustand";
import { shallow } from "zustand/shallow";

export function useStore<T, F>(
  store: UseBoundStore<StoreApi<T>>,
  selector: (state: T) => F,
  equalityFn: (a: F, b: F) => boolean = shallow,
  getServerSnapshot?: () => F
): F {
  // Step 0: If there is a getServerSnapshot function, call it exactly once
  //         (so it can populate its cache). Otherwise, fall back to selector.
  const initialState = getServerSnapshot
    ? getServerSnapshot()
    : selector(store.getState());

  // Keep track of selector & equalityFn references
  const selectorRef = useRef(selector);
  const equalityFnRef = useRef(equalityFn);
  const storeRef = useRef(store);

  // Hold local React state to trigger re‐renders
  const [state, setState] = useState<F>(initialState);

  useEffect(() => {
    selectorRef.current = selector;
    equalityFnRef.current = equalityFn;
    storeRef.current = store;
  }, [selector, equalityFn, store]);

  useEffect(() => {
    // Keep a local copy of the last “selected slice”
    let previousState = selectorRef.current(storeRef.current.getState());

    const listener = () => {
      try {
        const full = storeRef.current.getState();
        const nextSelected = selectorRef.current(full);

        // Only call setState if the slice truly changed
        if (!equalityFnRef.current(previousState, nextSelected)) {
          previousState = nextSelected;
          setState(nextSelected);
        }
      } catch (err) {
        console.error("Zustand subscription error:", err);
      }
    };

    // Subscribe to store changes
    const unsubscribe = storeRef.current.subscribe(listener);
    // Fire once to populate initial selected slice (in case it changed)
    listener();

    return () => unsubscribe();
  }, []);

  return state;
}
