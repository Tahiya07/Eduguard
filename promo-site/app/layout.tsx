import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EduGuard — Learning that stays yours",
  description: "Explore EduGuard, a local academic assistant for students and teachers.",
  icons: { icon: "/framework-icon.svg" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
