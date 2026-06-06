// components/LoginModal.tsx
"use client";

import React, { useState } from "react";
import { useAppDispatch } from "@/store/hooks";
import { closeModal, openModal } from "@/store/modalSlice";

export default function LoginModal() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const dispatch = useAppDispatch();
  const handleCloseModal = () => dispatch(closeModal());
  const handleOpenModal = (type: "signup") => dispatch(openModal({ type }));

  const handleLoginSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    console.log("Logging in with:", { email, password });
    handleCloseModal(); // actually invoke the function
  };
 
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center">

      {/* Modal Window */}
      <div className="relative w-full max-w-sm bg-white rounded-lg shadow-lg p-6 z-10">
        {/* Close “X” */}
        <button
          onClick={handleCloseModal}
          className="absolute top-3 right-3 text-gray-500 hover:text-gray-700"
        >
          &#10005;
        </button>

        <h2 className="text-2xl font-semibold mb-4 text-center text-black">
          Login
        </h2>

        <form onSubmit={handleLoginSubmit}>
          <label
            htmlFor="login-email"
            className="block text-sm font-medium text-gray-700"
          >
            Email
          </label>
          <input
            id="login-email"
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mt-1 mb-4 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
          />

          <label
            htmlFor="login-password"
            className="block text-sm font-medium text-gray-700"
          >
            Password
          </label>
          <input
            id="login-password"
            type="password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 mb-6 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
          />

          <button
            type="submit"
            className="w-full bg-indigo-600 text-white py-2 rounded-md font-medium hover:bg-indigo-700 transition"
          >
            Sign In
          </button>
        </form>

        <div className="mt-4 text-center">
          <p className="text-sm text-gray-600">
            Don’t have an account?{" "}
            <button
              onClick={() => handleOpenModal("signup")}
              className="text-indigo-600 hover:underline"
            >
              Sign Up
            </button>
          </p>
        </div>
      </div>
    </div>
  );
}
