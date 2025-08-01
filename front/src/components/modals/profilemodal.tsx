import React, { useRef, useState } from "react";
import Image from 'next/image';

const mockUser = {
  name: "Nate Genie",
  email: "nate@example.com",
  avatar: null as string | null, // base64 or url
  plan: "Pro",
  renewal: "2024-07-01",
  card: "**** **** **** 4242",
};

const TABS = [
  { key: "profile", label: "Profile" },
  { key: "subscription", label: "Subscription" },
  { key: "payment", label: "Payment" },
  { key: "sportsbooks", label: "Sportsbooks" }, // New tab
  { key: "settings", label: "Settings" },
];

const SPORTSBOOKS = [
  { name: "DraftKings", icon: "https://seeklogo.com/images/D/draftkings-logo-6B5B6B6B2C-seeklogo.com.png" },
  { name: "FanDuel", icon: "https://seeklogo.com/images/F/fanduel-logo-6B6B6B6B2C-seeklogo.com.png" },
  { name: "BetMGM", icon: "https://seeklogo.com/images/B/betmgm-logo-6B6B6B6B2C-seeklogo.com.png" },
  { name: "Caesars", icon: "https://seeklogo.com/images/C/caesars-sportsbook-logo-6B6B6B6B2C-seeklogo.com.png" },
  { name: "PointsBet", icon: "https://seeklogo.com/images/P/pointsbet-logo-6B6B6B6B2C-seeklogo.com.png" },
];

import { useAppDispatch } from "@/store/hooks";
import { closeModal } from "@/store/modalSlice";

const ProfileModal: React.FC = () => {
  const [tab, setTab] = useState("profile");
  const [name, setName] = useState(mockUser.name);
  const [email, setEmail] = useState(mockUser.email);
  const [avatar, setAvatar] = useState<string | null>(mockUser.avatar);
  const [saving, setSaving] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const dispatch = useAppDispatch();

  const handleAvatarChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (ev) => {
        setAvatar(ev.target?.result as string);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleSave = () => {
    setSaving(true);
    setTimeout(() => {
      setSaving(false);
      // TODO: Save to backend
      alert("Profile updated!");
    }, 1200);
  };

  return (
    <div className="relative z-10 bg-[#181f32] rounded-xl md:rounded-2xl shadow-xl border border-[#232b3e] w-full max-w-sm md:max-w-xl mx-4 md:mx-auto min-h-[420px] flex flex-col items-stretch">
      {/* Close Button */}
      <button
        className="absolute top-3 md:top-4 right-3 md:right-4 z-20 bg-[#232b3e] text-[#f5f6fa] rounded-full p-1.5 md:p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow border border-[#3a4151]"
        style={{ width: 32, height: 32 }}
        onClick={() => dispatch(closeModal())}
        aria-label="Close profile modal"
      >
        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      {/* Tabs */}
      <div className="flex border-b border-[#232b3e] overflow-x-auto no-scrollbar bg-[#181f32] pr-12 md:pr-16">
        {TABS.map((t) => (
          <button
            key={t.key}
            className={`flex-1 min-w-[80px] md:min-w-[120px] py-3 md:py-4 px-2 md:px-4 text-sm md:text-lg font-semibold transition-colors whitespace-nowrap
              ${tab === t.key ? "text-primary border-b-4 border-primary bg-[#181f32]" : "text-[#a0aec0] hover:text-primary hover:bg-[#232b3e]/40"}`}
            onClick={() => setTab(t.key)}
            style={{ outline: 'none' }}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="h-1 w-full bg-gradient-to-r from-primary/10 to-transparent mb-4 md:mb-6" />
      <div className="p-6 md:p-10 lg:p-12 flex-1 overflow-y-auto">
        {tab === "profile" && (
          <>
            <h2 className="text-xl md:text-2xl font-bold text-primary mb-4 md:mb-6">Edit Profile</h2>
            <div className="flex flex-col items-center mb-4 md:mb-6">
              <div className="relative group mb-2">
                <Image
                  src={avatar || "/genielogo.png"}
                  alt="Profile"
                  width={96}
                  height={96}
                  className="w-20 h-20 md:w-24 md:h-24 rounded-full object-cover border-4 border-gold bg-[#232b3e] shadow-lg cursor-pointer"
                  onClick={() => fileInputRef.current?.click()}
                />
                <button
                  className="absolute bottom-1 md:bottom-2 right-1 md:right-2 bg-primary text-white rounded-full p-1 shadow hover:bg-gold transition"
                  onClick={() => fileInputRef.current?.click()}
                  title="Change profile picture"
                  type="button"
                >
                  <span className="text-sm md:text-lg">✏️</span>
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={handleAvatarChange}
                />
              </div>
              <span className="text-[#a0aec0] text-xs">Click to change</span>
            </div>
            <form className="w-full flex flex-col gap-3 md:gap-4" onSubmit={e => { e.preventDefault(); handleSave(); }}>
              <div>
                <label className="block text-[#a0aec0] text-sm mb-1">Display Name</label>
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary text-sm md:text-base"
                  value={name}
                  onChange={e => setName(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="block text-[#a0aec0] text-sm mb-1">Email</label>
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary text-sm md:text-base"
                  value={email}
                  onChange={e => setEmail(e.target.value)}
                  type="email"
                  required
                />
              </div>
              <div className="flex gap-3 md:gap-4 mt-4 md:mt-6">
                <button
                  type="submit"
                  className="flex-1 bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors disabled:opacity-60 text-sm md:text-base"
                  disabled={saving}
                >
                  {saving ? "Saving..." : "Save"}
                </button>
                <button
                  type="button"
                  className="flex-1 bg-[#232b3e] text-[#f5f6fa] py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-[#232b3e]/70 transition-colors text-sm md:text-base"
                  onClick={() => window.location.reload()}
                >
                  Cancel
                </button>
              </div>
            </form>
          </>
        )}
        {tab === "subscription" && (
          <div>
            <h2 className="text-xl md:text-2xl font-bold text-primary mb-4 md:mb-6">Subscription</h2>
            <div className="mb-4">
              <div className="text-base md:text-lg text-[#f5f6fa] font-semibold">Current Plan: <span className="text-gold">{mockUser.plan}</span></div>
              <div className="text-sm text-[#a0aec0]">Renews on: {mockUser.renewal}</div>
            </div>
            <button className="w-full bg-gold text-[#232b3e] py-2 rounded-lg font-semibold hover:bg-primary hover:text-gold transition-colors mb-2 text-sm md:text-base">Change Plan</button>
            <button className="w-full bg-[#232b3e] text-red-400 py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-[#232b3e]/70 transition-colors text-sm md:text-base">Cancel Subscription</button>
          </div>
        )}
        {tab === "payment" && (
          <div>
            <h2 className="text-xl md:text-2xl font-bold text-primary mb-4 md:mb-6">Payment Method</h2>
            <div className="mb-4">
              <div className="text-base md:text-lg text-[#f5f6fa] font-semibold">Card on file:</div>
              <div className="text-sm md:text-base text-[#a0aec0] mb-2">{mockUser.card}</div>
            </div>
            <form className="flex flex-col gap-3 md:gap-4">
              <input
                className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary text-sm md:text-base"
                placeholder="Card Number"
                type="text"
                maxLength={19}
              />
              <div className="flex gap-2">
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary text-sm md:text-base"
                  placeholder="MM/YY"
                  type="text"
                  maxLength={5}
                />
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary text-sm md:text-base"
                  placeholder="CVC"
                  type="text"
                  maxLength={4}
                />
              </div>
              <button className="w-full bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors mt-2 text-sm md:text-base">Update Card</button>
            </form>
          </div>
        )}
        {tab === "sportsbooks" && (
          <div>
            <h2 className="text-xl md:text-2xl font-bold text-primary mb-4 md:mb-6">Connected Sportsbooks</h2>
            <div className="flex flex-col gap-3 md:gap-4">
              {SPORTSBOOKS.map((sb, idx) => (
                <div key={sb.name} className="flex items-center justify-between bg-[#232b3e] rounded-lg px-3 md:px-4 py-3">
                  <div className="flex items-center gap-2 md:gap-3">
                                         <Image
                       src={sb.icon}
                       alt={sb.name}
                       width={32}
                       height={32}
                       className="w-6 h-6 md:w-8 md:h-8 rounded bg-white object-contain"
                     />
                    <span className="text-sm md:text-base text-[#f5f6fa] font-semibold">{sb.name}</span>
                  </div>
                  {/* Simulate connection status for demo */}
                  {idx % 2 === 0 ? (
                    <div className="flex items-center gap-1 md:gap-2">
                      <span className="text-green-400 text-xs font-bold">Connected</span>
                      <button className="bg-[#181f32] text-[#f5f6fa] px-2 md:px-3 py-1 rounded hover:bg-red-500 hover:text-white transition text-xs md:text-sm">Disconnect</button>
                      <button className="bg-primary text-white px-2 md:px-3 py-1 rounded hover:bg-gold hover:text-[#232b3e] transition text-xs md:text-sm">Sync</button>
                    </div>
                  ) : (
                    <button className="bg-primary text-white px-3 md:px-4 py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition text-sm md:text-base">Connect</button>
                  )}
                </div>
              ))}
              <button className="mt-4 w-full bg-[#232b3e] text-primary py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-primary hover:text-[#232b3e] transition-colors text-sm md:text-base">+ Add Sportsbook</button>
            </div>
          </div>
        )}
        {tab === "settings" && (
          <div>
            <h2 className="text-xl md:text-2xl font-bold text-primary mb-4 md:mb-6">Account Settings</h2>
            <form className="flex flex-col gap-4 md:gap-6 max-w-md mx-auto">
              {/* Change Password */}
              <div>
                <label className="block text-[#a0aec0] text-sm mb-1">Change Password</label>
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary mb-2 text-sm md:text-base"
                  type="password"
                  placeholder="Current Password"
                />
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary mb-2 text-sm md:text-base"
                  type="password"
                  placeholder="New Password"
                />
                <input
                  className="w-full px-3 md:px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary text-sm md:text-base"
                  type="password"
                  placeholder="Confirm New Password"
                />
                <button type="button" className="mt-2 w-full bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors text-sm md:text-base">Update Password</button>
              </div>
              {/* Notifications Toggle */}
              <div className="flex items-center justify-between">
                <span className="text-[#a0aec0] text-sm">Enable Notifications</span>
                <input type="checkbox" className="form-checkbox h-5 w-5 text-primary rounded focus:ring-primary" />
              </div>
              {/* Two-Factor Auth Toggle */}
              <div className="flex items-center justify-between">
                <span className="text-[#a0aec0] text-sm">Two-Factor Authentication</span>
                <input type="checkbox" className="form-checkbox h-5 w-5 text-primary rounded focus:ring-primary" />
              </div>
              {/* Download Data */}
              <button type="button" className="w-full bg-[#232b3e] text-primary py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-primary hover:text-[#232b3e] transition-colors text-sm md:text-base">Download Account Data</button>
              {/* Log out all devices */}
              <button type="button" className="w-full bg-[#232b3e] text-[#f5f6fa] py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-gold hover:text-[#232b3e] transition-colors text-sm md:text-base">Log Out of All Devices</button>
              {/* Danger Zone */}
              <div className="mt-6 md:mt-8 border-t border-[#232b3e] pt-4 md:pt-6">
                <div className="text-red-400 font-semibold mb-2">Danger Zone</div>
                <button type="button" className="w-full bg-[#232b3e] text-red-400 py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-red-900/30 transition-colors text-sm md:text-base">Delete Account</button>
                <div className="text-xs text-[#a0aec0] mt-2">This action is irreversible. All your data will be permanently deleted.</div>
              </div>
            </form>
          </div>
        )}
      </div>
    </div>
  );
};

export default ProfileModal; 