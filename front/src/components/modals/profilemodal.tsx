import React, { useRef, useState, useEffect } from "react";

const TABS = [
  { key: "profile", label: "Profile" },
  { key: "subscription", label: "Subscription" },
  { key: "payment", label: "Payment" },
  { key: "sportsbooks", label: "Sportsbooks" },
  { key: "settings", label: "Settings" },
];

const SPORTSBOOKS = [
  { name: "DraftKings", icon: "https://seeklogo.com/images/D/draftkings-logo-6B5B6B6B2C-seeklogo.com.png" },
  { name: "FanDuel", icon: "https://seeklogo.com/images/F/fanduel-logo-6B6B6B6B2C-seeklogo.com.png" },
  { name: "BetMGM", icon: "https://seeklogo.com/images/B/betmgm-logo-6B6B6B6B2C-seeklogo.com.png" },
  { name: "Caesars", icon: "https://seeklogo.com/images/C/caesars-sportsbook-logo-6B6B6B6B2C-seeklogo.com.png" },
  { name: "PointsBet", icon: "https://seeklogo.com/images/P/pointsbet-logo-6B6B6B6B2C-seeklogo.com.png" },
];

import { useAppDispatch, useAppSelector } from "@/store/hooks";
import { closeModal } from "@/store/modalSlice";

const ProfileModal: React.FC = () => {
  const dispatch = useAppDispatch();
  const user = useAppSelector((state: any) => state.auth.user);

  const [tab, setTab] = useState("profile");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [avatar, setAvatar] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // TEMP: seeded UUID for development
  const userId = user?.id || "3fa85f64-5717-4562-b3fc-2c963f66afa6";

  // Fetch existing profile on mount with detailed error handling
  useEffect(() => {
    if (!userId) return;
    const url = `/api/profile?id=${userId}`;
    console.log("Loading profile from", url);

    fetch(url)
      .then(async res => {
        if (!res.ok) {
          const text = await res.text();
          console.error("Server error response:", text);
          throw new Error(text || `Request failed with status ${res.status}`);
        }
        return res.json();
      })
      .then(data => {
        setName(data.full_name);
        setEmail(data.email);
        setAvatar(data.avatar_url);
      })
      .catch(err => console.error("Load profile failed:", err.message));
  }, [userId]);

  const handleAvatarChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = ev => setAvatar(ev.target?.result as string);
      reader.readAsDataURL(file);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const res = await fetch("/api/profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: userId,
          full_name: name,
          email,
          avatar,
        }),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || res.statusText);
      }
      dispatch(closeModal());
    } catch (err: any) {
      console.error("Update failed:", err);
      alert("Update failed: " + err.message);
    } finally {
      setSaving(false);
    }
  };
  return (
    <div className="relative z-10 bg-[#181f32] rounded-2xl shadow-xl border border-[#232b3e] w-full max-w-2xl p-0 flex flex-col items-stretch">
      {/* Close Button */}
      <button
        className="absolute top-4 right-4 z-20 bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow border border-[#3a4151]"
        style={{ width: 36, height: 36 }}
        onClick={() => dispatch(closeModal())}
        aria-label="Close profile modal"
      >
        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      {/* Tabs */}
      <div className="flex border-b border-[#232b3e]">
        {TABS.map((t) => (
          <button
            key={t.key}
            className={`flex-1 py-4 text-lg font-semibold transition-colors ${tab === t.key ? "text-primary border-b-2 border-primary bg-[#181f32]" : "text-[#a0aec0] hover:text-primary"}`}
            onClick={() => setTab(t.key)}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="p-10 md:p-12">
        {tab === "profile" && (
          <>
            <h2 className="text-2xl font-bold text-primary mb-6">Edit Profile</h2>
            <div className="flex flex-col items-center mb-6">
              <div className="relative group mb-2">
                <img
                  src={avatar || "/genielogo.png"}
                  alt="Profile"
                  className="w-24 h-24 rounded-full object-cover border-4 border-gold bg-[#232b3e] shadow-lg cursor-pointer"
                  onClick={() => fileInputRef.current?.click()}
                />
                <button
                  className="absolute bottom-2 right-2 bg-primary text-white rounded-full p-1 shadow hover:bg-gold transition"
                  onClick={() => fileInputRef.current?.click()}
                  title="Change profile picture"
                  type="button"
                >
                  <span className="text-lg">✏️</span>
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
            <form className="w-full flex flex-col gap-4" onSubmit={e => { e.preventDefault(); handleSave(); }}>
              <div>
                <label className="block text-[#a0aec0] text-sm mb-1">Display Name</label>
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary"
                  value={name}
                  onChange={e => setName(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="block text-[#a0aec0] text-sm mb-1">Email</label>
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary"
                  value={email}
                  onChange={e => setEmail(e.target.value)}
                  type="email"
                  required
                />
              </div>
              <div className="flex gap-4 mt-6">
                <button
                  type="submit"
                  className="flex-1 bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors disabled:opacity-60"
                  disabled={saving}
                >
                  {saving ? "Saving..." : "Save"}
                </button>
                <button
                  type="button"
                  className="flex-1 bg-[#232b3e] text-[#f5f6fa] py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-[#232b3e]/70 transition-colors"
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
            <h2 className="text-2xl font-bold text-primary mb-6">Subscription</h2>
            <div className="mb-4">
              <div className="text-lg text-[#f5f6fa] font-semibold">Current Plan: <span className="text-gold">{user.plan}</span></div>
              <div className="text-sm text-[#a0aec0]">Renews on: {user.renewal}</div>
            </div>
            <button className="w-full bg-gold text-[#232b3e] py-2 rounded-lg font-semibold hover:bg-primary hover:text-gold transition-colors mb-2">Change Plan</button>
            <button className="w-full bg-[#232b3e] text-red-400 py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-[#232b3e]/70 transition-colors">Cancel Subscription</button>
          </div>
        )}
        {tab === "payment" && (
          <div>
            <h2 className="text-2xl font-bold text-primary mb-6">Payment Method</h2>
            <div className="mb-4">
              <div className="text-lg text-[#f5f6fa] font-semibold">Card on file:</div>
              <div className="text-base text-[#a0aec0] mb-2">{user.card}</div>
            </div>
            <form className="flex flex-col gap-4">
              <input
                className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary"
                placeholder="Card Number"
                type="text"
                maxLength={19}
              />
              <div className="flex gap-2">
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary"
                  placeholder="MM/YY"
                  type="text"
                  maxLength={5}
                />
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary"
                  placeholder="CVC"
                  type="text"
                  maxLength={4}
                />
              </div>
              <button className="w-full bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors mt-2">Update Card</button>
            </form>
          </div>
        )}
        {tab === "sportsbooks" && (
          <div>
            <h2 className="text-2xl font-bold text-primary mb-6">Connected Sportsbooks</h2>
            <div className="flex flex-col gap-4">
              {SPORTSBOOKS.map((sb, idx) => (
                <div key={sb.name} className="flex items-center justify-between bg-[#232b3e] rounded-lg px-4 py-3">
                  <div className="flex items-center gap-3">
                    <img src={sb.icon} alt={sb.name} className="w-8 h-8 rounded bg-white object-contain" />
                    <span className="text-[#f5f6fa] font-semibold">{sb.name}</span>
                  </div>
                  {/* Simulate connection status for demo */}
                  {idx % 2 === 0 ? (
                    <div className="flex items-center gap-2">
                      <span className="text-green-400 text-xs font-bold">Connected</span>
                      <button className="bg-[#181f32] text-[#f5f6fa] px-3 py-1 rounded hover:bg-red-500 hover:text-white transition">Disconnect</button>
                      <button className="bg-primary text-white px-3 py-1 rounded hover:bg-gold hover:text-[#232b3e] transition">Sync</button>
                    </div>
                  ) : (
                    <button className="bg-primary text-white px-4 py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition">Connect</button>
                  )}
                </div>
              ))}
              <button className="mt-4 w-full bg-[#232b3e] text-primary py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-primary hover:text-[#232b3e] transition-colors">+ Add Sportsbook</button>
            </div>
          </div>
        )}
        {tab === "settings" && (
          <div>
            <h2 className="text-2xl font-bold text-primary mb-6">Account Settings</h2>
            <form className="flex flex-col gap-6 max-w-md mx-auto">
              {/* Change Password */}
              <div>
                <label className="block text-[#a0aec0] text-sm mb-1">Change Password</label>
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary mb-2"
                  type="password"
                  placeholder="Current Password"
                />
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary mb-2"
                  type="password"
                  placeholder="New Password"
                />
                <input
                  className="w-full px-4 py-2 rounded-lg bg-[#232b3e] text-[#f5f6fa] border border-[#232b3e] focus:outline-none focus:border-primary"
                  type="password"
                  placeholder="Confirm New Password"
                />
                <button type="button" className="mt-2 w-full bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors">Update Password</button>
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
              <button type="button" className="w-full bg-[#232b3e] text-primary py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-primary hover:text-[#232b3e] transition-colors">Download Account Data</button>
              {/* Log out all devices */}
              <button type="button" className="w-full bg-[#232b3e] text-[#f5f6fa] py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-gold hover:text-[#232b3e] transition-colors">Log Out of All Devices</button>
              {/* Danger Zone */}
              <div className="mt-8 border-t border-[#232b3e] pt-6">
                <div className="text-red-400 font-semibold mb-2">Danger Zone</div>
                <button type="button" className="w-full bg-[#232b3e] text-red-400 py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-red-900/30 transition-colors">Delete Account</button>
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