import Link from "next/link";
import type { ReactNode } from "react";

const windowsDownload = process.env.NEXT_PUBLIC_EDUGUARD_DRIVE_URL?.trim();
const macDownload = process.env.NEXT_PUBLIC_EDUGUARD_MAC_URL?.trim();
const androidStore = process.env.NEXT_PUBLIC_EDUGUARD_ANDROID_URL?.trim();
const iosStore = process.env.NEXT_PUBLIC_EDUGUARD_IOS_URL?.trim();

const features = [
  { number: "01", title: "Learn from your material", text: "Ask questions and summarize course notes with answers grounded in the documents you provide." },
  { number: "02", title: "Make assessment clearer", text: "Give teachers tools for Bloom level classification and question review." },
  { number: "03", title: "Keep work local", text: "On supported desktop builds, document processing and AI inference stay on the device." },
];

function DownloadAction({ href, children }: { href?: string; children: ReactNode }) {
  if (!href) return <span className="download-action unavailable" aria-disabled="true">Coming soon</span>;
  return <a className="download-action" href={href} target="_blank" rel="noreferrer">{children}</a>;
}

export default function Home() {
  return (
    <main>
      <nav className="topbar wrap" aria-label="Main navigation">
        <Link href="#top" className="brand"><span className="brand-mark">E</span><span>EduGuard</span></Link>
        <div className="top-links"><a href="#why-eduguard">Why EduGuard</a><a href="#platforms">Platforms</a><a href="#guide">Quick guide</a></div>
        <a className="nav-cta" href="#platforms">Get EduGuard <span aria-hidden="true">↗</span></a>
      </nav>

      <section className="hero wrap" id="top">
        <div className="hero-copy">
          <p className="eyebrow"><span className="eyebrow-dot" /> PRIVATE ACADEMIC INTELLIGENCE</p>
          <h1>Better learning.<br /><span>More thoughtful teaching.</span></h1>
          <p className="hero-lede">EduGuard brings practical AI tools to students and educators, with a focus on academic intent and learning materials you choose.</p>
          <div className="hero-actions"><a className="button-primary" href="#platforms">Get EduGuard <span aria-hidden="true">↓</span></a><a className="button-quiet" href="#why-eduguard">Explore the experience <span aria-hidden="true">→</span></a></div>
          <div className="hero-proof"><span>✳</span> Built for student learning and teacher workflows</div>
        </div>
        <div className="hero-visual" aria-label="EduGuard learning workspace preview">
          <div className="visual-orbit orbit-one" /><div className="visual-orbit orbit-two" />
          <div className="visual-card card-back"><span className="mini-label">YOUR MATERIAL</span><div className="skeleton-line long" /><div className="skeleton-line medium" /><div className="skeleton-line short" /><div className="card-note"><span className="note-dot" /> Pages indexed locally</div></div>
          <div className="visual-card card-front"><div className="visual-top"><span className="brand-mark small">E</span><span className="mini-label">STUDENT WORKSPACE</span><span className="online-dot" /></div><div className="prompt-box"><span className="mini-label">ASK ABOUT YOUR NOTES</span><strong>Explain this concept with an example…</strong></div><div className="answer-box"><span className="answer-badge">EDUGUARD</span><div className="skeleton-line long" /><div className="skeleton-line medium" /><div className="skeleton-line long" /><div className="source-pill">Source · Lecture notes, p. 4</div></div></div>
          <div className="floating-bloom"><span className="bloom-symbol">✳</span><div><strong>Bloom-aware tools</strong><small>Made for educators</small></div></div>
          <div className="visual-caption">A focused space to learn and teach</div>
        </div>
      </section>

      <section className="trust-strip"><div className="wrap trust-inner"><span>DESIGNED FOR</span><b>Students</b><i /><b>Teachers</b><i /><b>Academic material</b><i /><b>Local-first work</b></div></section>

      <section className="section wrap" id="why-eduguard">
        <div className="section-heading"><div><p className="eyebrow">A MORE FOCUSED WORKFLOW</p><h2>Tools that support<br /><span>the work of learning.</span></h2></div><p>Use your own course material as context, shape clearer questions, and keep the learning process in view.</p></div>
        <div className="feature-grid">{features.map((feature) => <article className="feature-card" key={feature.number}><span className="feature-number">{feature.number}</span><div className="feature-icon" aria-hidden="true">{feature.number === "01" ? "⌕" : feature.number === "02" ? "✳" : "◉"}</div><h3>{feature.title}</h3><p>{feature.text}</p><a href="#guide" aria-label={`Learn more about ${feature.title}`}>Discover the workflow <span>→</span></a></article>)}</div>
      </section>

      <section className="platform-section" id="platforms"><div className="wrap section"><div className="section-heading"><div><p className="eyebrow">GET STARTED</p><h2>Choose your<br /><span>platform.</span></h2></div><p>Each release is built for its own platform. The desktop edition includes local models and needs around 3 GB of download and storage space.</p></div>
        <div className="platform-grid">
          <article className="platform-card platform-featured"><div className="platform-head"><span className="platform-icon">▣</span><span className="platform-state">DESKTOP</span></div><h3>Windows</h3><p>Portable desktop package with local AI models. Works offline after setup.</p><DownloadAction href={windowsDownload}>Download from Google Drive <span>↗</span></DownloadAction><small className="platform-foot">Windows 10 or 11 · about 3 GB</small></article>
          <article className="platform-card"><div className="platform-head"><span className="platform-icon">◩</span><span className="platform-state">DESKTOP</span></div><h3>macOS</h3><p>A separate Mac build is needed. The Windows package does not run on macOS.</p><DownloadAction href={macDownload}>Mac download</DownloadAction><small className="platform-foot">Mac release link will appear here</small></article>
          <article className="platform-card"><div className="platform-head"><span className="platform-icon">▤</span><span className="platform-state">MOBILE</span></div><h3>Android</h3><p>The Android app will be published as its own Google Play release.</p><DownloadAction href={androidStore}>Open Google Play</DownloadAction><small className="platform-foot">Google Play listing coming soon</small></article>
          <article className="platform-card"><div className="platform-head"><span className="platform-icon">▱</span><span className="platform-state">MOBILE</span></div><h3>iPhone &amp; iPad</h3><p>The iOS app will be published as a separate App Store release.</p><DownloadAction href={iosStore}>Open App Store</DownloadAction><small className="platform-foot">App Store listing coming soon</small></article>
        </div>
        <p className="platform-note">Mobile releases are still in preparation. Their installation and any large model downloads will follow the relevant app store requirements and show the required size information.</p>
      </div></section>

      <section className="section wrap" id="guide"><div className="section-heading"><div><p className="eyebrow">YOUR FIRST FEW MINUTES</p><h2>Start with your<br /><span>own material.</span></h2></div><p>Keep it simple: install the right build, open a workspace, and bring a document you are allowed to use.</p></div>
        <div className="guide-grid"><article><span>01</span><h3>Install the app</h3><p>Download the package for your device and follow the installation instructions.</p></article><article><span>02</span><h3>Choose a workspace</h3><p>Open Student for study help or Teacher for assessment and Bloom tools.</p></article><article><span>03</span><h3>Add course material</h3><p>Drop in a supported PDF or document. EduGuard prepares it for questions and summaries.</p></article></div>
      </section>

      <section className="closing wrap"><div><p className="eyebrow">LEARNING, WITH PURPOSE</p><h2>Bring your materials.<br /><span>Keep your intent.</span></h2></div><a className="button-light" href="#platforms">Find your EduGuard release <span>↗</span></a></section>

      <footer className="footer wrap"><Link href="#top" className="brand"><span className="brand-mark">E</span><span>EduGuard</span></Link><p>Local academic assistance for more thoughtful learning.</p><a href="#top">Back to top ↑</a><small>© {new Date().getFullYear()} EduGuard</small></footer>
    </main>
  );
}
