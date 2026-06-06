"use client";
import React from "react";
import Navbar from "@/components/navigation/navbar";

const DashboardLayout = ({ children }: { children: React.ReactNode }) => {
  return (
    <div className="flex h-screen overflow-hidden bg-[#0a0f1a]">
      <Navbar />
      <div className="flex-1 overflow-y-auto bg-[#0a0f1a]">
        {children}
      </div>
    </div>
  );
};

export default DashboardLayout;

