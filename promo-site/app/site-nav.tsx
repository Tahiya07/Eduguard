"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

const links = [
  { href: "/", label: "Home" },
  { href: "/guide/student", label: "Student" },
  { href: "/guide/teacher", label: "Teacher" },
  { href: "/guide/federated-bloom-training", label: "Federated Bloom" },
  { href: "/guide/how-it-works", label: "How it works" },
];
const navbarFrost = { backdropFilter: "blur(18px) saturate(135%)", WebkitBackdropFilter: "blur(18px) saturate(135%)" } as const;
const drawerFrost = { backdropFilter: "blur(24px) saturate(145%)", WebkitBackdropFilter: "blur(24px) saturate(145%)" } as const;

export default function SiteNav() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const closeMenu = useCallback(() => { setOpen(false); menuButton.current?.focus(); }, []);
  const active = (href: string) => href === "/" ? pathname === href : pathname.startsWith(href);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape" && open) closeMenu(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, closeMenu]);
  useEffect(() => {
    if (!panel.current) return;
    if (open) panel.current.removeAttribute("inert");
    else panel.current.setAttribute("inert", "");
  }, [open]);

  return <>
    <header className="nav-pill-wrap"><nav className="nav-pill" style={navbarFrost} aria-label="Primary navigation">
      <Link href="/" onClick={() => setOpen(false)} className="nav-pill-brand"><img src="/framework-icon.svg" alt="" aria-hidden="true" className="nav-logo-icon" />EduGuard</Link>
      <span className="nav-pill-divider" aria-hidden="true" />
      <div className="nav-pill-links">{links.map(link => <Link key={link.href} href={link.href} aria-current={active(link.href) ? "page" : undefined} className={`floating-nav-link ${active(link.href) ? "floating-nav-link-active" : ""}`}>{link.label}</Link>)}</div>
      <button type="button" ref={menuButton} className="nav-pill-menu" aria-expanded={open} aria-controls="mobile-navigation" aria-label="Open navigation menu" onClick={() => setOpen(true)}><svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round"><path d="M4 7h16M4 12h16M4 17h16" /></svg></button>
    </nav></header>
    <div ref={panel} id="mobile-navigation" className={`mobile-nav ${open ? "mobile-nav-open" : ""}`} aria-hidden={!open}>
      <button type="button" className="mobile-nav-backdrop" onClick={closeMenu} aria-label="Close navigation menu" tabIndex={open ? 0 : -1} />
      <aside className="mobile-nav-panel" style={drawerFrost} role="dialog" aria-modal="true" aria-label="EduGuard navigation">
        <div className="mobile-nav-heading"><div><span className="mobile-nav-kicker">EduGuard</span><h2>Explore your workspace</h2></div><button type="button" onClick={closeMenu} className="mobile-nav-close" aria-label="Close navigation menu"><svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="m6 6 12 12M18 6 6 18" /></svg></button></div>
        <nav className="mobile-nav-links" aria-label="Mobile navigation">{links.map(link => <Link key={link.href} href={link.href} onClick={() => setOpen(false)} aria-current={active(link.href) ? "page" : undefined} className={`mobile-nav-link ${active(link.href) ? "mobile-nav-link-active" : ""}`}><span>{link.label}</span><span aria-hidden="true">›</span></Link>)}</nav>
        <p className="mobile-nav-foot">Private, local academic intelligence<br />for focused learning and assessment.</p>
      </aside>
    </div>
  </>;
}
