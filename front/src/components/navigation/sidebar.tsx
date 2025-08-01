// Navbar.tsx
"use client";
import React, { useState } from 'react';
import Logo from '../../images/genielogo.png';
import { useRouter, usePathname } from 'next/navigation';
import { useAppDispatch } from '@/store/hooks';
import { openModal, ModalType } from '@/store/modalSlice';
import { useTheme } from '@/components/ThemeProvider';
import { UserButton, useUser } from '@clerk/nextjs';
import {
  HomeIcon,
  CpuChipIcon,
  ShieldCheckIcon,
  CurrencyDollarIcon,
  ScaleIcon,
  Bars3Icon,
  XMarkIcon,
} from '@heroicons/react/24/outline';
import Image from 'next/image';

// Organized navigation with better grouping
const NAV_SECTIONS = [
  {
    title: "Overview",
    items: [
      { name: "Dashboard", href: "/", icon: HomeIcon },
    ]
  },
  {
    title: "AI Predictions", 
    items: [
      { name: "AI Picks", href: "/aipicks", icon: CpuChipIcon },
      { name: "Safe Picks", href: "/safepicks", icon: ShieldCheckIcon },
    ]
  },
  {
    title: "My Betting",
    items: [
      { name: "Your Bets", href: "/yourbets", icon: CurrencyDollarIcon },
      { name: "Discrepancies", href: "/errors", icon: ScaleIcon },
    ]
  }
];

const Navbar: React.FC = () => {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { user } = useUser();
  const dispatch = useAppDispatch();
  const router = useRouter();
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();

  const handleOpenModal = (type: ModalType, payload: unknown = null) => {
    dispatch(openModal({ type, payload }));
  };

  const handleNavigation = (href: string) => {
    router.push(href);
    setMobileMenuOpen(false); // Close mobile menu after navigation
  };

  // Demo: mock unread notifications count
  const unreadCount = 2;

  return (
    <>
      {/* Mobile Menu Overlay */}
      {mobileMenuOpen && (
        <div 
          className="fixed inset-0 bg-black/50 z-40 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Mobile Menu */}
      <div className={`fixed inset-y-0 left-0 z-50 w-80 bg-[#101624] transform transition-transform duration-300 ease-in-out lg:hidden ${
        mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
      }`}>
        <div className="flex flex-col h-full">
          {/* Mobile Header */}
          <div className="flex items-center justify-between p-4 border-b border-[#232b3e]/50">
            <div className="flex items-center gap-3">
              <Image 
                src={Logo} 
                width={32} 
                height={32} 
                className="rounded-full bg-gradient-to-br from-primary/20 to-gold/20 p-1 shadow-lg ring-2 ring-primary/30" 
                alt="Bet Genie logo" 
              />
              <span className="text-primary text-lg font-extrabold tracking-tight bg-gradient-to-r from-primary to-gold bg-clip-text text-transparent">
                Bet Genie
              </span>
            </div>
            <button
              onClick={() => setMobileMenuOpen(false)}
              className="bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200"
            >
              <XMarkIcon className="w-5 h-5" />
            </button>
          </div>

          {/* Mobile User Profile */}
          {user?.firstName && (
            <div className="p-4 border-b border-[#232b3e]/50">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-gradient-to-br from-gold to-primary flex items-center justify-center text-base font-bold text-[#232b3e] shadow-lg">
                  <UserButton />
                </div>
                <div>
                  <div className="text-sm font-semibold text-[#f5f6fa]">
                    Welcome back {user?.username}
                  </div>
                  <div className="text-xs text-[#a0aec0]">Ready to win?</div>
                </div>
              </div>
            </div>
          )}

          {/* Mobile Navigation */}
          <div className="flex-1 overflow-y-auto p-4">
            {NAV_SECTIONS.map((section, sectionIndex) => (
              <div key={section.title} className={`${sectionIndex > 0 ? 'mt-6' : ''}`}>
                <h3 className="text-xs font-semibold text-[#a0aec0] uppercase tracking-wider mb-3 px-2">
                  {section.title}
                </h3>
                <ul className="flex flex-col gap-1">
                  {section.items.map((item) => {
                    const isActive = pathname === item.href;
                    const IconComponent = item.icon;
                    return (
                      <li key={item.name}>
                        <button
                          className={`w-full flex items-center gap-3 px-3 py-3 rounded-lg text-left transition-all duration-200 relative group
                            ${isActive 
                              ? 'text-primary font-semibold bg-primary/10 shadow-sm border border-primary/20' 
                              : 'text-[#f5f6fa] hover:bg-[#181f32] hover:text-primary hover:shadow-sm'
                            }
                          `}
                          onClick={() => handleNavigation(item.href)}
                        >
                          <IconComponent className="w-5 h-5 flex-shrink-0" />
                          <span className="text-sm font-medium">{item.name}</span>
                          {isActive && (
                            <span className="absolute right-2 w-2 h-2 bg-primary rounded-full"></span>
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}

            {/* Mobile Action Buttons */}
            <div className="mt-6 space-y-3">
              <button
                className="w-full bg-[#232b3e] text-[#f5f6fa] rounded-lg p-3 flex items-center justify-center gap-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200"
                onClick={() => handleOpenModal('notifications')}
              >
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
                </svg>
                <span>Notifications</span>
                {unreadCount > 0 && (
                  <span className="bg-red-500 text-white text-xs rounded-full px-1.5 py-0.5 font-bold">
                    {unreadCount}
                  </span>
                )}
              </button>

              <button
                className="w-full bg-[#232b3e] text-[#f5f6fa] rounded-lg p-3 flex items-center justify-center gap-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200"
                onClick={toggleTheme}
              >
                {theme === 'dark' ? (
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3v1m0 16v1m8.66-13.66l-.71.71M4.05 19.07l-.71.71M21 12h-1M4 12H3m16.66 4.95l-.71-.71M4.05 4.93l-.71-.71M16 12a4 4 0 11-8 0 4 4 0 018 0z" />
                  </svg>
                ) : (
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12.79A9 9 0 1111.21 3a7 7 0 009.79 9.79z" />
                  </svg>
                )}
                <span>{theme === 'dark' ? 'Light Mode' : 'Dark Mode'}</span>
              </button>
            </div>

            {/* Login Button for non-authenticated users */}
            {!user?.firstName && (
              <div className="mt-6">
                <button
                  className="w-full bg-gradient-to-r from-primary to-gold text-white py-3 px-4 rounded-lg font-semibold hover:shadow-lg hover:shadow-primary/25 transition-all duration-200 transform hover:scale-[1.02]"
                  onClick={() => handleOpenModal("login")}
                >
                  Login to Continue
                </button>
              </div>
            )}
          </div>

          {/* Mobile Footer */}
          <div className="p-4 border-t border-[#232b3e]/50">
            <div className="text-xs text-[#a0aec0] text-center">
              © 2025 BetGenie
            </div>
          </div>
        </div>
      </div>

      {/* Desktop Sidebar */}
      <nav className={`hidden lg:flex h-screen ${collapsed ? 'w-[64px]' : 'w-[280px]'} bg-[#101624] flex-col z-50 border-r border-[#232b3e] transition-all duration-300 ease-in-out shadow-xl`}>
        {/* Header Section - Fixed */}
        <div className="flex flex-col flex-shrink-0">
          {/* Logo & Brand */}
          <div className={`flex flex-col items-center py-4 ${collapsed ? 'px-2' : 'px-6'} border-b border-[#232b3e]/50`}>
            <Image 
              src={Logo} 
              width={collapsed ? 32 : 48} 
              height={collapsed ? 32 : 48} 
              className="rounded-full bg-gradient-to-br from-primary/20 to-gold/20 p-1 mb-2 shadow-lg ring-2 ring-primary/30" 
              alt="Bet Genie logo" 
            />
            {!collapsed && (
              <span className="text-primary text-xl font-extrabold tracking-tight bg-gradient-to-r from-primary to-gold bg-clip-text text-transparent">
                Bet Genie
              </span>
            )}
          </div>

          {/* User Profile Section */}
          {user?.firstName && (
            <div className={`py-3 ${collapsed ? 'px-2' : 'px-6'} border-b border-[#232b3e]/50`}>
              <div className={`flex flex-col items-center`}>
                <div className={`w-10 h-10 rounded-full bg-gradient-to-br from-gold to-primary flex items-center justify-center text-base font-bold text-[#232b3e] mb-2 shadow-lg`}>
                  <UserButton />
                </div>
                {!collapsed && (
                  <>
                    <div className="text-sm font-semibold text-[#f5f6fa]">
                      Welcome back {user?.username}
                    </div>
                    <div className="text-xs text-[#a0aec0] mt-1">Ready to win?</div>
                  </>
                )}
              </div>
            </div>
          )}

          {/* Action Buttons */}
          <div className={`flex ${collapsed ? 'flex-col gap-2 items-center py-3' : 'justify-center gap-3 py-3'} ${collapsed ? 'px-2' : 'px-6'} border-b border-[#232b3e]/50`}>
            {/* Sidebar Toggle */}
            <button
              className="bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow-lg border border-[#3a4151] hover:border-primary/50"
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

            {/* Notifications */}
            <button
              className="relative bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow-lg border border-[#3a4151] hover:border-primary/50"
              style={{ width: 36, height: 36 }}
              onClick={() => handleOpenModal('notifications')}
              aria-label="Show notifications"
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
              </svg>
              {unreadCount > 0 && (
                <span className="absolute -top-1 -right-1 bg-red-500 text-white text-xs rounded-full px-1.5 py-0.5 font-bold animate-pulse shadow-lg">
                  {unreadCount}
                </span>
              )}
            </button>

            {/* Theme Toggle */}
            <button
              className="bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow-lg border border-[#3a4151] hover:border-primary/50"
              style={{ width: 36, height: 36 }}
              onClick={toggleTheme}
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? (
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3v1m0 16v1m8.66-13.66l-.71.71M4.05 19.07l-.71.71M21 12h-1M4 12H3m16.66 4.95l-.71-.71M4.05 4.93l-.71-.71M16 12a4 4 0 11-8 0 4 4 0 018 0z" />
                </svg>
              ) : (
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12.79A9 9 0 1111.21 3a7 7 0 009.79 9.79z" />
                </svg>
              )}
            </button>
          </div>
        </div>

        {/* Navigation Sections - Scrollable */}
        <div className={`flex-1 overflow-y-auto ${collapsed ? 'px-2' : 'px-4'} py-3`}>
          {NAV_SECTIONS.map((section, sectionIndex) => (
            <div key={section.title} className={`${sectionIndex > 0 ? 'mt-5' : ''}`}>
              {!collapsed && (
                <h3 className="text-xs font-semibold text-[#a0aec0] uppercase tracking-wider mb-2 px-2">
                  {section.title}
                </h3>
              )}
              <ul className="flex flex-col gap-1">
                {section.items.map((item) => {
                  const isActive = pathname === item.href;
                  const IconComponent = item.icon;
                  return (
                    <li key={item.name}>
                      <button
                        className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-left transition-all duration-200 relative group
                          ${isActive 
                            ? 'text-primary font-semibold bg-primary/10 shadow-sm border border-primary/20' 
                            : 'text-[#f5f6fa] hover:bg-[#181f32] hover:text-primary hover:shadow-sm'
                          }
                          ${collapsed ? 'justify-center px-2' : ''}
                        `}
                        onClick={() => router.push(item.href)}
                      >
                        {/* Icon */}
                        <IconComponent className={`w-5 h-5 flex-shrink-0`} />
                        {/* Label */}
                        {!collapsed && (
                          <span className="text-sm font-medium">{item.name}</span>
                        )}
                        {/* Active indicator */}
                        {isActive && (
                          <span className="absolute right-2 w-2 h-2 bg-primary rounded-full"></span>
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}

          {/* Login Button for non-authenticated users */}
          {!user?.firstName && !collapsed && (
            <div className="mt-6">
              <button
                className="w-full bg-gradient-to-r from-primary to-gold text-white py-3 px-4 rounded-lg font-semibold hover:shadow-lg hover:shadow-primary/25 transition-all duration-200 transform hover:scale-[1.02]"
                onClick={() => handleOpenModal("login")}
              >
                Login to Continue
              </button>
            </div>
          )}
        </div>

        {/* Footer - Fixed at bottom */}
        <footer className={`flex-shrink-0 px-4 py-3 border-t border-[#232b3e]/50 ${collapsed ? 'px-2 text-center' : ''}`}>
          <div className="text-xs text-[#a0aec0] text-center">
            © 2025 BetGenie
          </div>
        </footer>
      </nav>

      {/* Mobile Header */}
      <div className="lg:hidden fixed top-0 left-0 right-0 z-30 bg-[#101624] border-b border-[#232b3e] px-4 py-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="bg-[#232b3e] text-[#f5f6fa] rounded-lg p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200"
            >
              <Bars3Icon className="w-5 h-5" />
            </button>
            <Image 
              src={Logo} 
              width={32} 
              height={32} 
              className="rounded-full bg-gradient-to-br from-primary/20 to-gold/20 p-1 shadow-lg ring-2 ring-primary/30" 
              alt="Bet Genie logo" 
            />
            <span className="text-primary text-lg font-extrabold tracking-tight bg-gradient-to-r from-primary to-gold bg-clip-text text-transparent">
              Bet Genie
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              className="relative bg-[#232b3e] text-[#f5f6fa] rounded-lg p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200"
              onClick={() => handleOpenModal('notifications')}
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
              </svg>
              {unreadCount > 0 && (
                <span className="absolute -top-1 -right-1 bg-red-500 text-white text-xs rounded-full px-1.5 py-0.5 font-bold animate-pulse">
                  {unreadCount}
                </span>
              )}
            </button>
            <div className="w-8 h-8 rounded-full bg-gradient-to-br from-gold to-primary flex items-center justify-center text-sm font-bold text-[#232b3e] shadow-lg">
              <UserButton />
            </div>
          </div>
        </div>
      </div>

      <style jsx global>{`
        @keyframes fade-in-up {
          0% { opacity: 0; transform: translateY(20px); }
          100% { opacity: 1; transform: translateY(0); }
        }
        .animate-fade-in-up {
          animation: fade-in-up 0.2s cubic-bezier(0.4,0,0.2,1);
        }
      `}</style>
    </>
  );
};

export default Navbar;