import Link from "next/link";
import SiteNav from "../site-nav";

type Step = { title: string; text: string; detail?: string };
const panelFrost = { backdropFilter: "blur(16px) saturate(125%)", WebkitBackdropFilter: "blur(16px) saturate(125%)" } as const;
export default function GuideLayout({ audience, title, intro, sections, previous, next }: {
  audience: string; title: string; intro: string; sections: { title: string; steps: Step[] }[];
  previous?: { href: string; label: string }; next?: { href: string; label: string };
}) {
  const theme = audience.startsWith("STUDENT") ? "student" : audience.startsWith("TEACHER") ? "teacher" : "system";
  const art = theme === "student"
    ? { eyebrow: "STUDY SESSION", title: "Cell biology · Week 04", message: "Explain the role of mitochondria", result: "Answer grounded in your lecture notes", chip: "3 passages found", symbol: "⌕" }
    : theme === "teacher"
      ? { eyebrow: "QUESTION REVIEW", title: "Assessment draft", message: "Compare two approaches and justify your choice.", result: "Bloom level · Evaluate", chip: "Ready to review", symbol: "✳" }
      : { eyebrow: "DOCUMENT WORKFLOW", title: "Your file, step by step", message: "Extract → chunk → retrieve", result: "Relevant context sent to the model", chip: "Index prepared", symbol: "◉" };
  const sectionId = (index: number) => `guide-section-${index + 1}`;
  return <><SiteNav /><main className={`wrap guide-page guide-page-${theme}`}>
    <Link href="/" className="breadcrumb">← EduGuard home</Link>
    <header className="guide-hero glass-panel" style={panelFrost}>
      <div className="guide-hero-copy"><p className="eyebrow"><span className="eyebrow-dot" />{audience}</p><h1>{title}</h1><p>{intro}</p><div className="guide-hero-tags"><span>Step-by-step</span><span>{sections.length} chapters</span><span>EduGuard demo</span></div></div>
      <div className="guide-art" aria-label={`${art.eyebrow}: ${art.result}`} role="img"><div className="guide-art-orbit orbit-a"/><div className="guide-art-orbit orbit-b"/><div className="guide-art-window"><div className="guide-art-top"><span className="guide-art-mark">E</span><span>{art.eyebrow}</span><i/></div><div className="guide-art-label">{art.title}</div><div className="guide-art-prompt"><span>{theme === "system" ? "PROCESS" : "YOUR TASK"}</span><b>{art.message}</b></div><div className="guide-art-answer"><span className="guide-art-symbol">{art.symbol}</span><div><strong>{art.result}</strong><small>{art.chip}</small></div></div><div className="guide-art-progress"><i/><i/><i/></div></div><span className="guide-art-float">{theme === "student" ? "NOTES READY" : theme === "teacher" ? "BLOOM AWARE" : "LOCAL-FIRST"}</span></div>
    </header>
    <nav className="guide-chapter-nav" aria-label="On this page">{sections.map((section, index) => <a key={section.title} href={`#${sectionId(index)}`}><span>{String(index + 1).padStart(2, "0")}</span>{section.title}</a>)}</nav>
    {sections.map((section, index) => <section className="guide-section" id={sectionId(index)} key={section.title}><div className="guide-section-heading"><span className="guide-section-count">{String(index + 1).padStart(2, "0")}</span><div><p>CHAPTER {String(index + 1).padStart(2, "0")}</p><h2>{section.title}</h2></div><span className="guide-section-line"/></div><div className="guide-steps">{section.steps.map((step, i) => <article className="glass-panel guide-step" style={panelFrost} key={step.title}><span className="step-index">{String(i + 1).padStart(2, "0")}</span><div className="guide-step-body"><span className="guide-step-kicker">{theme === "student" ? "STUDY FLOW" : theme === "teacher" ? "TEACHER TOOL" : "SYSTEM STAGE"}</span><h3>{step.title}</h3><p>{step.text}</p>{step.detail && <p className="guide-detail">{step.detail}</p>}</div><span className="guide-step-arrow" aria-hidden="true">↗</span></article>)}</div></section>)}
    <nav className="guide-pagination" aria-label="More guides">{previous ? <Link className="glass-panel guide-nav-card" style={panelFrost} href={previous.href}><span>← PREVIOUS GUIDE</span><b>{previous.label}</b></Link> : <span />}{next ? <Link className="glass-panel guide-nav-card next" style={panelFrost} href={next.href}><span>NEXT GUIDE →</span><b>{next.label}</b></Link> : <Link className="glass-panel guide-nav-card next" style={panelFrost} href="/"><span>BACK TO</span><b>EduGuard home →</b></Link>}</nav>
  </main><footer className="footer wrap"><Link href="/" className="brand"><span className="brand-mark">E</span><span>EduGuard</span></Link><p>Local academic assistance for more thoughtful learning.</p><Link href="/">Back to home ↑</Link><small>© {new Date().getFullYear()} EduGuard</small></footer></>;
}
