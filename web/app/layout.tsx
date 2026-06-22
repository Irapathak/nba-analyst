import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NBA Analyst LLM",
  description: "Expert NBA game analysis, player comparisons, and predictive commentary.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans text-white antialiased">{children}</body>
    </html>
  );
}
