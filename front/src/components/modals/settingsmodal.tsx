import React from "react";
import { useAppDispatch } from "@/store/hooks";
import { closeModal } from "@/store/modalSlice";

const SettingsModal: React.FC = () => {
  const dispatch = useAppDispatch();
  return (
    <div className="relative z-10 bg-[#181f32] rounded-2xl shadow-xl border border-[#232b3e] w-full max-w-md p-8 flex flex-col items-stretch">
      <button
        className="absolute top-4 right-4 z-20 bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow border border-[#3a4151]"
        style={{ width: 36, height: 36 }}
        onClick={() => dispatch(closeModal())}
        aria-label="Close settings modal"
      >
        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      <h2 className="text-2xl font-bold text-primary mb-6">Settings</h2>
      <div className="text-[#a0aec0]">Settings content coming soon...</div>
    </div>
  );
};

export default SettingsModal; 