import type { Metadata } from "next";
import { Inter } from "next/font/google";
import { Toaster } from "@/components/ui/sonner";
import "./globals.css";

const sans = Inter({ subsets: ["latin"], variable: "--font-sans" });

export const metadata: Metadata = {
  title: "Signify AI — ASL Recognition Studio",
  description: "Real-time American Sign Language letter recognition studio.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <body className={`${sans.variable}`}>
        {children}
        <Toaster position="bottom-center" richColors />
      </body>
    </html>
  );
}
