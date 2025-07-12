// Navbar.tsx
"use client";
import React, { useState } from 'react';
import { Bars3Icon, XMarkIcon } from '@heroicons/react/24/outline';
import Logo from '../../images/genielogo.png';
import { useRouter } from 'next/navigation';
import { useAppDispatch } from '@/store/hooks';
import { openModal, ModalType } from '@/store/modalSlice';
//#FDEFD7  #FAD6A5
const Navbar: React.FC = () => {
  const [isOpen, setIsOpen] = useState(false);
  const dispatch = useAppDispatch();
  const handleOpenModal = (type: ModalType, payload: any = null) => {
    dispatch(openModal({ type, payload }));
  };
  const router = useRouter();
  const navigation = [
    { name: "Dashboard", href: "/" },
    { name: "AIPicks",  href: "/aipicks" },
    { name: "Discrepencies", href: "/errors" },
    { name: "SafePicks", href: "/safepicks" },
    { name: "History", href: "/history" },
  ]
  return (
    <nav className="top-0 w-full bg-[#101624] shadow-lg z-50 rounded-b-2xl border-b border-[#232b3e]">
      <div className="max-w-7xl mx-auto px-6 sm:px-8 lg:px-12">
        <div className="flex items-center justify-between h-20">
          {/* Logo */}
          <div className="flex items-center gap-3 flex-shrink-0">
            <img src={Logo.src} width={44} height={44} className="rounded-full bg-[#181f32] p-1"/>
            <a href="/" className="text-primary text-2xl font-extrabold tracking-tight cursor-pointer" style={{letterSpacing: '0.01em'}}>
              Bet Genie
            </a>
          </div>

          {/* Desktop Links */}
          <div className="hidden md:flex space-x-6 ml-10">
            {navigation.map((text) => (
              <a
                key={text.name}
                className="text-[#a0aec0] hover:text-white px-3 py-2 rounded-lg text-lg font-medium transition-colors duration-150 cursor-pointer"
                onClick={()=>router.push(text.href)}>
                {text.name}
              </a>
            ))}
          </div>

          {/* Search Bar & CTA */}
          <div className="hidden md:flex items-center gap-4 ml-auto">
            <div className="relative">
              <input
                type="text"
                placeholder="Search"
                className="bg-[#181f32] text-[#f5f6fa] placeholder-[#a0aec0] rounded-lg px-4 py-2 focus:outline-none focus:ring-2 focus:ring-primary border border-[#232b3e] w-44"
              />
              <svg className="absolute right-3 top-1/2 -translate-y-1/2 w-5 h-5 text-primary" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
            </div>
            <button
              className="btn"
              onClick={()=>handleOpenModal("login")}
            >
              Login
            </button>
          </div>

          {/* Mobile toggle */}
          <div className="flex md:hidden">
            <button
              onClick={() => setIsOpen(!isOpen)}
              className="inline-flex items-center justify-center p-2 rounded-md text-primary hover:text-[#ffe7a0] focus:outline-none"
              aria-expanded={isOpen}
            >
              {isOpen ? <XMarkIcon className="h-7 w-7" /> : <Bars3Icon className="h-7 w-7" />}
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Menu */}
      {isOpen && (
        <div className="md:hidden bg-[#181f32] border-t border-[#232b3e] pb-4 rounded-b-2xl">
          <div className="px-4 pt-4 space-y-2">
            {navigation.map((text) => (
              <a
                key={text.name}
                className="block text-[#a0aec0] hover:text-white px-3 py-2 rounded-lg text-base font-medium transition-colors cursor-pointer"
                onClick={()=>{router.push(text.href); setIsOpen(false);}}>
                {text.name}
              </a>
            ))}
            <div className="mt-2 flex items-center gap-2">
              <input
                type="text"
                placeholder="Search"
                className="bg-[#232b3e] text-[#f5f6fa] placeholder-[#a0aec0] rounded-lg px-3 py-2 w-full focus:outline-none border border-[#232b3e]"
              />
            </div>
            <button
              className="btn w-full mt-2"
              onClick={()=>{handleOpenModal("login"); setIsOpen(false);}}
            >
              Login
            </button>
          </div>
        </div>
      )}
    </nav>
  );
};

export default Navbar;
