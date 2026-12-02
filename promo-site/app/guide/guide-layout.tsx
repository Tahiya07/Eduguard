import Link from "next/link";
import SiteNav from "../site-nav";

type Step = { title: string; text: string; detail?: string };
export default function GuideLayout({ audience, title, intro, sections, previous, next }: {
  audience: string; title: string; intro: string; sections: { title: string; steps: Step[] }[];
  previous?: { href: string; label: string }; next?: { href: string; label: string };
}) {
  return <><SiteNav /><main className="wrap guide-page">
    <Link href="/" className="breadcrumb">← EduGuard home</Link>
    <header className="guide-hero glass-panel"><p className="eyebrow"><span className="eyebrow-dot" />{audience}</p><h1>{title}</h1><p>{intro}</p></header>
    {sections.map((section, index) => <section className="guide-section" key={section.title}><div className="guide-section-heading"><span>{String(index + 1).padStart(2, "0")}</span><h2>{section.title}</h2></div><div className="guide-steps">{section.steps.map((step, i) => <article className="glass-panel guide-step" key={step.title}><span className="step-index">{String(i + 1).padStart(2, "0")}</span><div><h3>{step.title}</h3><p>{step.text}</p>{step.detail && <p className="guide-detail">{step.detail}</p>}</div></article>)}</div></section>)}
    <nav className="guide-pagination" aria-label="More guides">{previous ? <Link className="glass-panel guide-nav-card" href={previous.href}><span>← PREVIOUS GUIDE</span><b>{previous.label}</b></Link> : <span />}{next ? <Link className="glass-panel guide-nav-card next" href={next.href}><span>NEXT GUIDE →</span><b>{next.label}</b></Link> : <Link className="glass-panel guide-nav-card next" href="/"><span>BACK TO</span><b>EduGuard home →</b></Link>}</nav>
  </main><footer className="footer wrap"><Link href="/" className="brand"><span className="brand-mark">E</span><span>EduGuard</span></Link><p>Local academic assistance for more thoughtful learning.</p><Link href="/">Back to home ↑</Link><small>© {new Date().getFullYear()} EduGuard</small></footer></>;
}
