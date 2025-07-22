// Navbar.tsx
"use client";
import React, { useState } from 'react';
import Logo from '../../images/genielogo.png';
import { useRouter, usePathname } from 'next/navigation';
import { useAppDispatch } from '@/store/hooks';
import { openModal, ModalType } from '@/store/modalSlice';
import { useTheme } from '@/components/ThemeProvider';
import { logout } from '@/store/authSlice';

const NAV_LINKS = [
  { name: "Dashboard", href: "/", icon: "📊" },
  { name: "AI Picks", href: "/aipicks", icon: "🤖" },
  { name: "Your Bets", href: "/yourbets", icon: "🎯" },
  { name: "Discrepancies", href: "/errors", icon: "🔍" },
  { name: "Safe Picks", href: "/safepicks", icon: "🛡️" },
];

const USER = {
  name: "N",
  welcome: true, // set to false to show Login button
};

const Navbar: React.FC = () => {
  const [collapsed, setCollapsed] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const dispatch = useAppDispatch();
  const router = useRouter();
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();

  const handleOpenModal = (type: ModalType, payload: any = null) => {
    dispatch(openModal({ type, payload }));
  };

  // Demo: mock unread notifications count
  const unreadCount = 2;

  return (
    <nav className={`h-screen ${collapsed ? 'w-[64px]' : 'w-[240px]'} bg-[#101624] flex flex-col justify-between z-50 border-r border-[#232b3e] transition-all duration-300 ease-in-out shadow-xl`}>
      {/* Top: Logo & User */}
      <div>
        <div className={`flex flex-col items-center pt-6 pb-4 ${collapsed ? 'px-0' : 'px-4'}`}>
          <img src={Logo.src} width={collapsed ? 32 : 48} height={collapsed ? 32 : 48} className="rounded-full bg-[#181f32] p-1 mb-2 shadow-lg" alt="Bet Genie logo" />
          {!collapsed && <span className="text-primary text-2xl font-extrabold tracking-tight mb-1">Bet Genie</span>}
        </div>
        {/* Sidebar Toggle Button - now inside, below logo */}
        <div className="flex justify-center mb-4">
          <button
            className="bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow-lg border border-[#3a4151]"
            style={{ width: 36, height: 36 }}
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            <svg 
              className={`w-5 h-5 transition-transform duration-200 ${collapsed ? 'rotate-180' : ''}`}
              fill="none" 
              stroke="currentColor" 
              viewBox="0 0 24 24"
            >
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
            </svg>
          </button>
        </div>
        {/* Notifications Bell Button */}
        <div className="flex justify-center mb-2">
          <button
            className="relative bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow border border-[#3a4151]"
            style={{ width: 36, height: 36 }}
            onClick={() => handleOpenModal('notifications')}
            aria-label="Show notifications"
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
            </svg>
            {unreadCount > 0 && (
              <span className="absolute -top-1 -right-1 bg-red-500 text-white text-xs rounded-full px-1.5 py-0.5 font-bold animate-pulse">{unreadCount}</span>
            )}
          </button>
        </div>
        <div className={`relative flex flex-col items-center mb-8 cursor-pointer group ${collapsed ? 'px-0' : ''}`}
          onClick={() => setProfileMenuOpen((open) => !open)}
          tabIndex={0}
          onBlur={() => setTimeout(() => setProfileMenuOpen(false), 150)}
        >
          {USER.welcome ? (
            <>
              <div className={`w-10 h-10 rounded-full bg-gradient-to-br from-gold to-primary flex items-center justify-center text-base font-bold text-[#232b3e] mb-1 group-hover:ring-2 group-hover:ring-primary transition ${collapsed ? 'mx-auto' : ''}`}>
                {USER.name}
              </div>
              {!collapsed && <div className="text-sm font-semibold text-[#f5f6fa] group-hover:text-primary transition">Welcome back</div>}
              {!collapsed && <div className="text-xs text-[#a0aec0]">Ready to win?</div>}
              {/* Profile Dropdown */}
              {profileMenuOpen && !collapsed && (
                <div className="absolute left-0 top-full mt-2 w-48 bg-[#181f32] border border-[#232b3e] rounded-lg shadow-lg z-50 flex flex-col animate-fade-in-up">
                  <button className="px-4 py-3 text-left hover:bg-primary/10 text-[#f5f6fa]" onClick={() => { handleOpenModal('profile'); setProfileMenuOpen(false); }}>Profile</button>
                  <button className="px-4 py-3 text-left hover:bg-primary/10 text-[#f5f6fa]" onClick={() => { handleOpenModal('settings'); setProfileMenuOpen(false); }}>Settings</button>
                  <button className="px-4 py-3 text-left hover:bg-primary/10 text-red-400" onClick={() => { dispatch(logout()); setProfileMenuOpen(false); }}>Logout</button>
                </div>
              )}
            </>
          ) : (
            !collapsed && <button
              className="w-full bg-primary text-white py-2 px-4 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors"
              onClick={() => handleOpenModal("login")}
            >
              Login
            </button>
          )}
        </div>
        {/* Theme Toggle Button */}
        <div className="flex justify-center mb-4">
          <button
            className="bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow-lg border border-[#3a4151]"
            style={{ width: 36, height: 36 }}
            onClick={toggleTheme}
            aria-label="Toggle theme"
          >
            {theme === 'dark' ? (
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3v1m0 16v1m8.66-13.66l-.71.71M4.05 19.07l-.71.71M21 12h-1M4 12H3m16.66 4.95l-.71-.71M4.05 4.93l-.71-.71M16 12a4 4 0 11-8 0 4 4 0 018 0z" /></svg>
            ) : (
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12.79A9 9 0 1111.21 3a7 7 0 009.79 9.79z" /></svg>
            )}
          </button>
        </div>
        {/* Nav Links */}
        <ul className={`flex flex-col gap-1 ${collapsed ? 'px-0 items-center' : 'px-2'}`}>
          {NAV_LINKS.map((item) => {
            const isActive = pathname === item.href;
            return (
              <li key={item.name}>
                <button
                  className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg text-left transition-all duration-150 relative
                    ${isActive ? 'text-primary font-bold bg-[#181f32]' : 'text-[#f5f6fa] hover:bg-[#181f32] hover:text-primary'}
                    ${collapsed ? 'justify-center px-0' : ''}
                  `}
                  style={{ outline: 'none' }}
                  onClick={() => router.push(item.href)}
                >
                  {/* Left accent bar for active */}
                  {isActive && !collapsed && (
                    <span className="absolute left-0 top-2 bottom-2 w-1 rounded bg-primary" />
                  )}
                  <span className="text-xl w-6 text-center" aria-hidden>{item.icon}</span>
                  {!collapsed && <span className="text-base font-medium">{item.name}</span>}
                </button>
              </li>
            );
          })}
        </ul>
      </div>
      {/* Footer */}
      <footer className={`px-4 pb-4 pt-2 ${collapsed ? 'px-0 text-center' : ''}`}>
        <div className="text-xs text-[#a0aec0] text-center border-t border-[#232b3e] pt-3">© 2025 BetGenie</div>
      </footer>
      <style jsx global>{`
        @keyframes fade-in-up {
          0% { opacity: 0; transform: translateY(20px); }
          100% { opacity: 1; transform: translateY(0); }
        }
        .animate-fade-in-up {
          animation: fade-in-up 0.2s cubic-bezier(0.4,0,0.2,1);
        }
      `}</style>
    </nav>
  );
};

export default Navbar;
