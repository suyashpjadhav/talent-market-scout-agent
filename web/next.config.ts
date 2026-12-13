import type { NextConfig } from "next";

const rawApiUrl = (process.env.API_URL || "").trim().replace(/\/+$/, "");

if (process.env.NODE_ENV === "production" && !rawApiUrl) {
  throw new Error(
    "API_URL environment variable is required in production (e.g. https://talent-market-scout-api-xbzm.onrender.com)."
  );
}

const apiUrl = rawApiUrl || "http://localhost:8000";

const nextConfig: NextConfig = {
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${apiUrl}/:path*`,
      },
    ];
  },
};

export default nextConfig;
