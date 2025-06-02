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
    <nav className="top-0 w-full bg-champagne shadow-lg z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo */}
          <div className="items-center justify-center flex flex-shrink-0 gap-2">
            <img src={Logo.src} width={50}/>
            <a href="/" className="text-white text-2xl font-bold">
              BetGenie
            </a>
          </div>

          {/* Desktop Links */}
          <div className="hidden md:flex space-x-8">
            {navigation.map((text) => (
              <a
                key={text.name}
                className="daniel text-weight-400 hover:text-indigo-200 px-3 py-2 rounded-md text-lg font-medium transition-colors"
              onClick={()=>router.push(text.href)}>
                {text.name}
              </a>
            ))}
          </div>

          {/* CTA Button (Desktop) */}
          <div className="hidden md:flex">
            <a
              href="#get-started"
              className="ml-4 inline-flex items-center px-5 py-2 rounded-md bg-white text-indigo-600 hover:bg-indigo-50 font-medium transition"
              onClick={()=>handleOpenModal("login")}
            >
              Login
            </a>
          </div>

          {/* Mobile toggle */}
          <div className="flex md:hidden">
            <button
              onClick={() => setIsOpen(!isOpen)}
              className="inline-flex items-center justify-center p-2 rounded-md text-white hover:text-indigo-200 focus:outline-none"
              aria-expanded={isOpen}
            >
              {isOpen ? <XMarkIcon className="h-6 w-6" /> : <Bars3Icon className="h-6 w-6" />}
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Menu */}
      {isOpen && (
        <div className="md:hidden bg-gradient-to-r from-indigo-500 to-purple-600">
          <div className="px-2 pt-2 pb-3 space-y-1 sm:px-3">
            {["Home", "Features", "Pricing", "About", "Contact"].map((text) => (
              <a
                key={text}
                href={`#${text.toLowerCase()}`}
                className="block text-white hover:text-indigo-200 px-3 py-2 rounded-md text-base font-medium transition-colors"
              >
                {text}
              </a>
            ))}
            <a
              href="#get-started"
              className="block text-indigo-600 bg-white px-3 py-2 rounded-md text-base font-medium text-center hover:bg-indigo-50 transition"
              onClick={()=>handleOpenModal("login")}
            >
              Login
            </a>
          </div>
        </div>
      )}
    </nav>
  );
};

export default Navbar;
