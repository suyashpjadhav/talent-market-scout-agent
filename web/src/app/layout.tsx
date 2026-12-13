import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Talent Market Scout",
  description: "Evidence-backed talent market briefs for hiring teams",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
