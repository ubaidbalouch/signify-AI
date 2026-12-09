import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Signify AI — ASL Recognition Studio",
  description: "Simple, real-time American Sign Language letter recognition studio.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
