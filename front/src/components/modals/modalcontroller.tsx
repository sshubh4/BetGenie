// src/components/modals/ModalContainer.tsx
"use client";

import { ReactElement } from "react";
import { useAppSelector, useAppDispatch } from "@/store/hooks";
import { closeModal } from "@/store/modalSlice";
import LoginModal from "./loginmodal";
import SignupModal from "./signupmodal";

export default function ModalContainer() {
  const modalType = useAppSelector((state) => state.modal.modalType);
  const dispatch = useAppDispatch();
  
  const handleCloseModal = () => {
    dispatch(closeModal());
  };

  let ModalContent: ReactElement | null = null;
  switch (modalType) {
    case "login":
      ModalContent = <LoginModal />;
      break;
    case "signup":
      ModalContent = <SignupModal />;
      break;
    default:
      ModalContent = null;
  }

  if (!ModalContent) {
    return null;
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center">
      {/* Semi‐transparent backdrop */}
      <div
        className="absolute inset-0 bg-black opacity-50"
        onClick={handleCloseModal}
      />
      {/* Finally, render whichever modal the store says to open */}
      {ModalContent}
    </div>
  );
}
