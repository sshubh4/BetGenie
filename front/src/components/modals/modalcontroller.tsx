// src/components/modals/ModalContainer.tsx
"use client";

import { ReactElement } from "react";
import { useAppSelector, useAppDispatch } from "@/store/hooks";
import { closeModal } from "@/store/modalSlice";
import LoginModal from "./loginmodal";
import SignupModal from "./signupmodal";
import ProfileModal from "./profilemodal";
import NotificationsModal from "./notificationsmodal";
import SettingsModal from "./settingsmodal";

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
    case "profile":
      ModalContent = <ProfileModal />;
      break;
    case "notifications":
      ModalContent = <NotificationsModal />;
      break;
    case "settings":
      ModalContent = <SettingsModal />;
      break;
    default:
      ModalContent = null;
  }

  if (!ModalContent) {
    return null;
  }

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center animate-fade-in-modal">
      {/* Semi-transparent backdrop */}
      <div
        className="absolute inset-0 bg-black opacity-50 transition-opacity duration-300"
        onClick={handleCloseModal}
      />
      {/* Modal content with animation */}
      <div className="animate-scale-in-modal">
        {ModalContent}
      </div>
      <style jsx global>{`
        @keyframes fade-in-modal {
          0% { opacity: 0; }
          100% { opacity: 1; }
        }
        .animate-fade-in-modal {
          animation: fade-in-modal 0.25s cubic-bezier(0.4,0,0.2,1);
        }
        @keyframes scale-in-modal {
          0% { opacity: 0; transform: scale(0.95); }
          100% { opacity: 1; transform: scale(1); }
        }
        .animate-scale-in-modal {
          animation: scale-in-modal 0.25s cubic-bezier(0.4,0,0.2,1);
        }
      `}</style>
    </div>
  );
}
