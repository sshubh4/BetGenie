"use client";
import React from "react";
import ModalContainer from "@/components/modals/modalcontroller";

const LayoutClient = ({ children }: { children: React.ReactNode }) => {
  return (
    <div className="min-h-screen">
      <ModalContainer />
      {children}
    </div>
  );
};

export default LayoutClient; 