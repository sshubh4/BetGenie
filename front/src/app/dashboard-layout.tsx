"use client";
import React from "react";
import Navbar from "@/components/navigation/navbar";
import ModalContainer from "@/components/modals/modalcontroller";
import { useAuth } from '@/lib/authContext';

const DashboardLayout = ({ children }: { children: React.ReactNode }) => {
  const { isLoggedIn } = useAuth();
  if (!isLoggedIn) return <>{children}</>;
  return (
    <div className="flex h-screen overflow-hidden bg-[#0a0f1a]">
      <Navbar />
      <div className="flex-1 overflow-y-auto p-6">
        <ModalContainer />
        {children}
      </div>
    </div>
  );
};

export default DashboardLayout; 