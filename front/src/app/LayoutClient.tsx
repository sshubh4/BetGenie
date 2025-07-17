"use client";
import React from "react";
import Navbar from "@/components/navigation/navbar";
import ModalContainer from "@/components/modals/modalcontroller";
import { useAppSelector } from "@/store/hooks";

const LayoutClient = ({ children }: { children: React.ReactNode }) => {
  const isLoggedIn = useAppSelector((state) => state.auth.isLoggedIn);
  return isLoggedIn ? (
    <div className="flex h-screen overflow-hidden">
      <Navbar />
      <div className="flex-1 overflow-y-auto">
        <ModalContainer />
        {children}
      </div>
    </div>
  ) : (
    <div className="min-h-screen bg-[#101624] flex flex-col items-center justify-center">
      <ModalContainer />
      {children}
    </div>
  );
};

export default LayoutClient; 