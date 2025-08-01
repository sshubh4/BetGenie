"use client";
import React from "react";
import Navbar from "@/components/navigation/sidebar";

const DashboardLayout = ({ children }: { children: React.ReactNode }) => {
  return (
    <div className="flex h-screen overflow-hidden bg-[#0a0f1a]">
      <Navbar />
      <div className="flex-1 overflow-y-auto bg-[#0a0f1a] lg:pt-0 pt-16">
        {children}
      </div>
    </div>
  );
};

export default DashboardLayout; 