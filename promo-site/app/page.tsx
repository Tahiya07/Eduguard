import Link from "next/link";
import SiteNav from "./site-nav";

const blobUrl = process.env.NEXT_PUBLIC_EDUGUARD_DOWNLOAD_URL?.trim();
const downloadUrl = blobUrl
  ? (() => {
      const url = new URL(blobUrl);
      if (url.hostname.endsWith(".blob.vercel-storage.com")) url.searchParams.set("download", "1");
      return url.toString();
    })()
  : undefined;

function DownloadLink({ className }: { className: string }) {
  if (!downloadUrl) {
    return <span className={`${className} download-unavailable`} aria-disabled="true" title="Windows download is being prepared">Windows download coming soon</span>;
  }

  return <a className={className} href={downloadUrl}>Download EduGuard for Windows <span aria-hidden="true">↓</span></a>;
}

const features = [
  { number: "01", title: "Learn from your material", text: "Ask questions and summarize course notes with answers grounded in the documents you provide." },
  { number: "02", title: "Make assessment clearer", text: "Give teachers tools for Bloom level classification and question review." },
  { number: "03", title: "Keep work local", text: "On supported desktop builds, document processing and AI inference stay on the device." },
];

export default function Home() {
  return (
    <main>
      <SiteNav />

      <section className="hero wrap" id="top">
        <div className="hero-copy">
          <p className="eyebrow"><span className="eyebrow-dot" /> PRIVATE ACADEMIC INTELLIGENCE</p>
          <h1>Better learning.<br /><span>More thoughtful teaching.</span></h1>
          <p className="hero-lede">EduGuard brings practical AI tools to students and educators, with a focus on academic intent and learning materials you choose.</p>
          <div className="hero-actions"><DownloadLink className="button-primary" /><Link className="button-quiet" href="/guide/student">Explore the experience <span aria-hidden="true">→</span></Link></div>
          <div className="hero-proof"><span>✳</span> Built for student learning and teacher workflows</div>
        </div>
        <div className="hero-visual" aria-label="EduGuard learning workspace preview">
          <div className="visual-orbit orbit-one" /><div className="visual-orbit orbit-two" />
          <div className="visual-card card-back"><span className="mini-label">YOUR MATERIAL</span><div className="skeleton-line long" /><div className="skeleton-line medium" /><div className="skeleton-line short" /><div className="card-note"><span className="note-dot" /> Pages indexed locally</div></div>
          <div className="visual-card card-front"><div className="visual-top"><img src="/framework-icon.svg" alt="" aria-hidden="true" className="brand-mark small" /><span className="mini-label">STUDENT WORKSPACE</span><span className="online-dot" /></div><div className="prompt-box"><span className="mini-label">ASK ABOUT YOUR NOTES</span><strong>Explain this concept with an example…</strong></div><div className="answer-box"><span className="answer-badge">EDUGUARD</span><div className="skeleton-line long" /><div className="skeleton-line medium" /><div className="skeleton-line long" /><div className="source-pill">Source · Lecture notes, p. 4</div></div></div>
          <div className="floating-bloom"><span className="bloom-symbol">✳</span><div><strong>Bloom-aware tools</strong><small>Made for educators</small></div></div>
          <div className="visual-caption">A focused space to learn and teach</div>
        </div>
      </section>

      <section className="trust-strip"><div className="wrap trust-inner"><span>DESIGNED FOR</span><b>Students</b><i /><b>Teachers</b><i /><b>Academic material</b><i /><b>Local-first work</b></div></section>

      <section className="section wrap" id="why-eduguard">
        <div className="section-heading"><div><p className="eyebrow">A MORE FOCUSED WORKFLOW</p><h2>Tools that support<br /><span>the work of learning.</span></h2></div><p>Use your own course material as context, shape clearer questions, and keep the learning process in view.</p></div>
        <div className="feature-grid">{features.map((feature) => <article className="feature-card" key={feature.number}><span className="feature-number">{feature.number}</span><div className="feature-icon" aria-hidden="true">{feature.number === "01" ? "⌕" : feature.number === "02" ? "✳" : "◉"}</div><h3>{feature.title}</h3><p>{feature.text}</p><Link href={feature.number === "01" ? "/guide/student" : feature.number === "02" ? "/guide/teacher" : "/guide/how-it-works"} aria-label={`Learn more about ${feature.title}`}>Discover the workflow <span>→</span></Link></article>)}</div>
      </section>

      <section className="section wrap abstract-section" id="about-eduguard">
        <article className="glass-panel abstract-card">
          <p className="eyebrow">RESEARCH OVERVIEW</p>
          <h2>A lightweight academic assistance framework.</h2>
          <p>EduGuard is designed for offline, local deployment on CPU-based systems. It provides question reformulation at a requested cognitive level while preserving context, academic question answering, question creation, summarization, role-aware student and teacher workspaces, context-aware access control, and content screening.</p>
          <p>A Qwen2.5-0.5B-Instruct classifier predicts a question’s Bloom’s Taxonomy level and verifies reformulated questions. A LoRA supervised fine-tuned Qwen2.5-1.5B-Instruct model provides question reformulation, academic question answering, question creation, and summarization. Quantized Q4_K_M GGUF models support local CPU execution. Optional local Apply Training uses teacher-confirmed labels on one computer. A separate federated Bloom workflow lets multiple sites train locally and send model updates to a coordinator for evaluation and teacher approval; it requires an HTTPS connection and is not fully offline. Read the federated guide before setting it up.</p>
          <div className="abstract-metrics">
            <article><strong>0.8057</strong><span>FedProx round-20 classifier accuracy; macro-F1 0.7982 on Figshare test data (N=350).</span></article>
            <article><strong>0.8486</strong><span>Centralized classifier accuracy; macro-F1 0.8421 on the same test dataset.</span></article>
            <article><strong>92.59%</strong><span>Question reformulations reached the desired Bloom level across a separate 645-entry multitask test set.</span></article>
            <article><strong>80.34%</strong><span>Fully validated reformulations were successfully created across that evaluation.</span></article>
          </div>
          <p className="guide-detail">Closed-book academic QA reached 0.8204 similarity to gold responses using BGE-M3. Summarization ROUGE-1 was 0.3994 and ROUGE-Lsum was 0.3609. PrivacyGuard filtered all bad or unethical prompts in the reported evaluation but also rejected some good prompts, limiting its usefulness. Metrics reflect the specified test datasets and evaluation setup.</p>
        </article>
      </section>

      <section className="section wrap" id="guide"><div className="section-heading"><div><p className="eyebrow">CLEAR GUIDES FOR EVERY WORKSPACE</p><h2>Learn your way<br /><span>around EduGuard.</span></h2></div><p>Step-by-step instructions for student learning, teacher assessment tools, and the document workflow behind both.</p></div>
        <div className="guide-grid"><article><span>STUDENT</span><h3>Study with your notes</h3><p>Upload a document, ask questions grounded in it, and request focused summaries.</p><Link href="/guide/student">Open student guide →</Link></article><article><span>TEACHER</span><h3>Build and review questions</h3><p>Classify Bloom levels, rewrite questions, improve wording, and consult course material.</p><Link href="/guide/teacher">Open teacher guide →</Link></article><article><span>FEDERATED TRAINING</span><h3>Train Bloom across sites</h3><p>Learn what to enter in the federated panel, how a round works, and how teachers approve a model.</p><Link href="/guide/federated-bloom-training">Open federated guide →</Link></article><article><span>BEHIND THE SCENES</span><h3>Understand the workflow</h3><p>See what happens during upload, text extraction, chunking, retrieval, and answering.</p><Link href="/guide/how-it-works">How it works →</Link></article></div>
      </section>

      <section className="closing wrap"><div><p className="eyebrow">LEARNING, WITH PURPOSE</p><h2>Bring your materials.<br /><span>Keep your intent.</span></h2></div><DownloadLink className="button-light" /></section>

      <footer className="footer wrap"><Link href="#top" className="brand"><img src="/framework-icon.svg" alt="" aria-hidden="true" className="brand-mark" /><span>EduGuard</span></Link><p>Local academic assistance for more thoughtful learning.</p><a href="#top">Back to top ↑</a><small>© {new Date().getFullYear()} EduGuard</small></footer>
    </main>
  );
}
