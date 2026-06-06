// components/SignupModal.tsx
"use client";

import React, { useState } from "react";
import { useAppDispatch } from "@/store/hooks";
import { closeModal, openModal } from "@/store/modalSlice";

export default function SignupModal() {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const dispatch = useAppDispatch();
  const handleCloseModal = () => dispatch(closeModal());
  const handleOpenModal = (type: "login") => dispatch(openModal({ type }));

  const handleSignUpSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (password !== confirmPassword) {
      alert("Passwords do not match");
      return;
    }
    console.log("Signing up with:", { name, email, password });
    // TODO: hook into your real signup logic here
    handleCloseModal(); // actually invoke the function
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center">
      {/* Semi‐transparent backdrop (optional) */}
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
          Sign Up
        </h2>

        <form onSubmit={handleSignUpSubmit}>
          <label
            htmlFor="signup-name"
            className="block text-sm font-medium text-gray-700"
          >
            Name
          </label>
          <input
            id="signup-name"
            type="text"
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="mt-1 mb-4 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
          />

          <label
            htmlFor="signup-email"
            className="block text-sm font-medium text-gray-700"
          >
            Email
          </label>
          <input
            id="signup-email"
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mt-1 mb-4 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
          />

          <label
            htmlFor="signup-password"
            className="block text-sm font-medium text-gray-700"
          >
            Password
          </label>
          <input
            id="signup-password"
            type="password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 mb-4 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
          />

          <label
            htmlFor="signup-confirm-password"
            className="block text-sm font-medium text-gray-700"
          >
            Confirm Password
          </label>
          <input
            id="signup-confirm-password"
            type="password"
            required
            value={confirmPassword}
            onChange={(e) => setConfirmPassword(e.target.value)}
            className="mt-1 mb-6 block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
          />

          <button
            type="submit"
            className="w-full bg-indigo-600 text-white py-2 rounded-md font-medium hover:bg-indigo-700 transition"
          >
            Sign Up
          </button>
        </form>

        <div className="mt-4 text-center">
          <p className="text-sm text-gray-600">
            Already have an account?{" "}
            <button
              onClick={() => handleOpenModal("login")}
              className="text-indigo-600 hover:underline"
            >
              Sign In
            </button>
          </p>
        </div>
      </div>
    </div>
  );
}
