import React, { useState } from "react";
import { useAppDispatch } from "@/store/hooks";
import { closeModal } from "@/store/modalSlice";

const mockNotifications = [
  {
    id: 1,
    type: "win",
    message: "✅ Your bet on Yankees ML hit! You won 1.2 units.",
    time: "2m ago",
    unread: true,
  },
  {
    id: 2,
    type: "injury",
    message: "⚠️ Injury update: Shohei Ohtani is out tonight.",
    time: "10m ago",
    unread: true,
  },
  {
    id: 3,
    type: "pick",
    message: "🤖 New AI pick: Dodgers -1.5 vs Giants.",
    time: "1h ago",
    unread: false,
  },
  {
    id: 4,
    type: "info",
    message: "ℹ️ Your subscription renews in 3 days.",
    time: "3h ago",
    unread: false,
  },
];

const NotificationsModal: React.FC = () => {
  const dispatch = useAppDispatch();
  const [notifications, setNotifications] = useState(mockNotifications);

  const handleMarkAllRead = () => {
    setNotifications((prev) => prev.map((n) => ({ ...n, unread: false })));
  };
  const handleClearAll = () => {
    setNotifications([]);
  };

  return (
    <div className="relative z-10 bg-[#181f32] rounded-2xl shadow-xl border border-[#232b3e] w-full max-w-md p-0 flex flex-col items-stretch">
      {/* Close Button */}
      <button
        className="absolute top-4 right-4 z-20 bg-[#232b3e] text-[#f5f6fa] rounded-full p-2 hover:bg-primary hover:text-[#232b3e] transition-all duration-200 shadow border border-[#3a4151]"
        style={{ width: 36, height: 36 }}
        onClick={() => dispatch(closeModal())}
        aria-label="Close notifications modal"
      >
        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      <div className="px-8 pt-8 pb-4 flex flex-col gap-4">
        <h2 className="text-2xl font-bold text-primary mb-2">Notifications</h2>
        <div className="flex flex-col gap-2 max-h-80 overflow-y-auto">
          {notifications.length === 0 ? (
            <div className="text-[#a0aec0] text-center py-12">No notifications.</div>
          ) : (
            notifications.map((n) => (
              <div
                key={n.id}
                className={`flex items-start gap-3 rounded-lg px-3 py-2 ${n.unread ? "bg-[#232b3e] font-bold text-[#f5f6fa]" : "text-[#a0aec0]"}`}
              >
                <span className="text-xl" aria-hidden>{n.message.slice(0,2)}</span>
                <div className="flex-1">
                  <div>{n.message.slice(2)}</div>
                  <div className="text-xs text-[#a0aec0] mt-1">{n.time}</div>
                </div>
              </div>
            ))
          )}
        </div>
        <div className="flex gap-2 mt-4">
          <button
            className="flex-1 bg-primary text-white py-2 rounded-lg font-semibold hover:bg-gold hover:text-[#232b3e] transition-colors disabled:opacity-60"
            onClick={handleMarkAllRead}
            disabled={notifications.every((n) => !n.unread)}
          >
            Mark all as read
          </button>
          <button
            className="flex-1 bg-[#232b3e] text-[#f5f6fa] py-2 rounded-lg font-semibold border border-[#232b3e] hover:bg-red-500 hover:text-white transition-colors disabled:opacity-60"
            onClick={handleClearAll}
            disabled={notifications.length === 0}
          >
            Clear all
          </button>
        </div>
      </div>
    </div>
  );
};

export default NotificationsModal; 