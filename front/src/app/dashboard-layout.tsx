"use client";
import React from "react";
import Navbar from "@/components/navigation/navbar";

const DashboardLayout = ({ children }: { children: React.ReactNode }) => {
  return (
    <div className="flex h-screen overflow-hidden bg-[#0a0f1a]">
      <Navbar />
      
        {children}
      
    </div>
  );
};

export default DashboardLayout; 