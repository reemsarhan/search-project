import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Search Project",
  description: "E-commerce search engine on the ESCI dataset",
};

const NAV = [
  { href: "/", label: "Browse" },
  { href: "/indexing", label: "Indexing" },
  { href: "/dashboard", label: "Evaluation" },
];

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="flex min-h-full flex-col bg-gray-50 text-gray-900">
        <header className="sticky top-0 z-10 border-b bg-white">
          <nav className="mx-auto flex max-w-7xl items-center gap-6 px-6 py-3">
            <Link href="/" className="text-lg font-bold">🔎 Search Project</Link>
            {NAV.map((n) => (
              <Link key={n.href} href={n.href} className="text-sm text-gray-600 hover:text-black">
                {n.label}
              </Link>
            ))}
          </nav>
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 px-6 py-6">{children}</main>
      </body>
    </html>
  );
}
