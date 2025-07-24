// src/store/modalSlice.ts
import { createSlice, PayloadAction } from '@reduxjs/toolkit';

export type ModalType = "" | "login" | "signup" | "profile" | "notifications" | "settings"; 
// ↳ Add more string literals here as you create more modal variants.

interface ModalState {
  modalType: ModalType;
  payload: unknown;  // optional data you might pass into some modals
}

const initialState: ModalState = {
  modalType: "",
  payload: null,
};

export const modalSlice = createSlice({
  name: 'modal',
  initialState,
  reducers: {
    openModal: (state, action: PayloadAction<{ type: ModalType, payload?: unknown }>) => {
      state.modalType = action.payload.type;
      state.payload = action.payload.payload || null;
    },
    closeModal: (state) => {
      state.modalType = "";
      state.payload = null;
    },
  },
});

export const { openModal, closeModal } = modalSlice.actions;

export default modalSlice.reducer;
