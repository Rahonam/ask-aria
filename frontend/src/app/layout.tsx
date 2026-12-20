import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Ask ARIA — Investment Research Workspace",
  description:
    "Multi-agent investment research assistant powered by LangGraph, NL2SQL, Hybrid RAG, and Quantitative Analytics.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen">{children}</body>
    </html>
  );
}
