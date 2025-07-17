import type { NextConfig } from "next";

const nextConfig = {
  async rewrites() {
    return [
      { source: "/api/signup", destination: "http://localhost:8080/signup" },
      { source: "/api/profile", destination: "http://localhost:8080/profile" },
    ];
  },
};
export default nextConfig;

