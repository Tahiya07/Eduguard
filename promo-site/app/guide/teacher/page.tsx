import GuideLayout from "../guide-layout";

export default function TeacherGuide() {
  return <GuideLayout audience="TEACHER GUIDE" title="Prepare clearer assessments." intro="Teacher Studio brings together Bloom-level classification, question rewriting, wording review, summarization, subject Q&A, and an ongoing consultation workspace." sections={[
    { title: "Prepare optional reference material", steps: [
      { title: "Open Teacher Studio", text: "Choose Teacher in the EduGuard navigation. The demo workspace opens directly." },
      { title: "Upload or paste course documents", text: "Open Reference material, then drag and drop a supported file or click to select one. File upload starts automatically and the app indexes the document. You can also paste text into the material area and add it as reference content." },
      { title: "Know when material is needed", text: "Bloom classification, rewrite, and wording improvement can work from a question you enter directly. Uploaded reference material is useful for asking about questions inside a document, summarizing a document, and material-grounded Q&A or consultation." },
    ]},
    { title: "Use each assessment tool", steps: [
      { title: "Check Bloom level", text: "Enter one question to classify it. To extract questions from an uploaded question sheet, ask naturally: “From the PDF, list the Bloom level of question no. 3” or “List every question and its Bloom level.” Review the returned question text and classification together." },
      { title: "Rewrite to a level", text: "Enter the original question, choose the target Bloom level, and request a rewrite. The goal is to keep the topic while changing the kind of thinking students must demonstrate. Review the result to ensure it still matches the intended curriculum." },
      { title: "Improve wording", text: "Enter a question to improve grammar and clarity while keeping its meaning. This tool is for wording polish; it does not intentionally change the question’s Bloom level." },
      { title: "Summarize text", text: "Paste text for a concise summary, or upload reference material and ask to summarize the document. You can request a particular format, length, or focus." },
      { title: "Ask questions", text: "Ask about a subject or request practice questions. With reference material, the response can use that content; without it, the local model answers from its general knowledge." },
      { title: "Consult", text: "Use the continuing conversation to plan assessments, discuss Bloom levels and action verbs, or draft questions from your material. Choose whether Consult may use uploaded material only or uploaded material plus general knowledge. A draft is not automatically classified or rewritten; use the separate tools to review it." },
    ]},
    { title: "Review before using", steps: [
      { title: "Treat outputs as drafts", text: "Confirm factual accuracy, curriculum fit, accessibility, and the cognitive demand you intended. Bloom classifications are model predictions and should support professional review rather than replace it." },
      { title: "Move between tools", text: "A practical workflow is: draft or paste a question, improve its wording if needed, classify its Bloom level, then rewrite toward a target level if the assessment needs a different cognitive demand." },
    ]},
  ]} previous={{ href: "/guide/student", label: "Student guide" }} next={{ href: "/guide/federated-bloom-training", label: "Federated Bloom training" }} />;
}
