import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LLM Inference Capacity Planner",
  description: "Theoretical sizing calculator for LLM inference deployments"
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
