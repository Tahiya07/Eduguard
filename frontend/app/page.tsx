import Link from "next/link";
import { LazyVideo } from "./home-client";

const features = [
  ["Source-grounded answers", "Private FAISS retrieval keeps every response tied to material you are authorized to use."],
  ["Bloom-aware learning", "A dedicated classifier adjusts response structure to the cognitive task—not just the wording."],
  ["Local by design", "CPU-ready, offline inference keeps academic material on your own machine."],
];

const mechanisms = [
  ["mechanism-local-university.mp4", "01", "Local academic workspace", "University learning materials stay inside a focused, local academic environment."],
  ["mechanism-teacher-workflow.mp4", "02", "Teacher moderation workflow", "Bloom classification and moderation support better assessment questions."],
  ["mechanism-privacy-guard.mp4", "03", "Privacy guardrails", "Separated sources and privacy checks keep each workflow within its boundary."],
];

export default function Home() {
  return (
    <main className="page-wrap fade-in">
      <section className="relative mx-auto max-w-4xl pt-0 pb-10 text-center sm:pt-0 sm:pb-20">
        <p className="eyebrow">Local academic intelligence</p>
        <h1 className="display mx-auto mt-5 max-w-4xl text-4xl font-extrabold leading-[.96] sm:text-5xl lg:text-6xl 2xl:text-7xl">
          Private academic intelligence,
          <br />
          <span className="text-[#416ce4]">built for your university.</span>
        </h1>
        <p className="mx-auto mt-6 max-w-xl text-[.96rem] leading-7 text-[#718096]">
          Ask, summarize, classify, and learn from academic material with local Bloom-aware AI and
          privacy-preserving retrieval.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <Link className="btn-primary" href="/student">
            Student workspace <span>→</span>
          </Link>
          <Link className="btn-primary" href="/teacher">
            Teacher workspace <span>→</span>
          </Link>
        </div>
        {process.env.NEXT_PUBLIC_EDUGUARD_DEMO_MODE === "0" && <p className="mt-4 text-sm text-slate-500">
          First time here, or need to recover a code? <Link className="text-[#355cda] underline" href="/access">Set up or manage local access</Link>.
        </p>}
        <div className="glass-card mx-auto mt-12 grid max-w-3xl gap-4 rounded-[28px] p-5 text-left sm:grid-cols-[1.2fr_.8fr] sm:p-7">
          <div>
            <span className="status">Local · Offline</span>
            <h2 className="section-title mt-4 text-2xl">Learning assistance with meaningful boundaries.</h2>
            <p className="section-copy">
              {process.env.NEXT_PUBLIC_EDUGUARD_DEMO_MODE === "0"
                ? "Public and protected corpora remain distinct. The generator stays local. Student and teacher workflows share the same server-enforced protection model."
                : "Demo mode opens student and teacher workspaces directly. Uploaded learning materials stay on this local computer."}
            </p>
          </div>
          <div className="glass-pill rounded-[20px] p-5">
            <p className="eyebrow">System focus</p>
            <div className="mt-5 grid gap-3 text-sm">
              <div className="flex items-center justify-between">
                <span>Bloom routing</span>
                <b className="text-[#355cda]">Ready</b>
              </div>
              <div className="flex items-center justify-between">
                <span>Source retrieval</span>
                <b className="text-[#355cda]">Local</b>
              </div>
              <div className="flex items-center justify-between">
                <span>Privacy checks</span>
                <b className="text-[#355cda]">Active</b>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="home-mechanisms">
        <div className="home-mechanisms-heading">
          <div>
            <p className="eyebrow">How the system works</p>
            <h2 className="section-title">The mechanism, made visible.</h2>
          </div>
          <p>Three local layers support academic assistance without leaving the university workflow.</p>
        </div>
        <div className="home-mechanism-grid">
          {mechanisms.map(([video, number, title, copy]) => (
            <article className="glass-card home-mechanism-card" key={video}>
              <LazyVideo src={`/${video}`} label={title} />
              <div className="home-mechanism-copy">
                <span>{number}</span>
                <h3>{title}</h3>
                <p>{copy}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="grid gap-5 md:grid-cols-3">
        {features.map(([title, copy], index) => (
          <article className="glass-card lift rounded-[22px] p-6" key={title}>
            <span className="grid h-9 w-9 place-items-center rounded-xl bg-[#e7efff] text-sm font-bold text-[#426bdc]">
              0{index + 1}
            </span>
            <h2 className="section-title mt-5 text-lg">{title}</h2>
            <p className="section-copy">{copy}</p>
          </article>
        ))}
      </section>
    </main>
  );
}
