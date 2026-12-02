import GuideLayout from "../guide-layout";

export default function HowItWorksGuide() {
  return <GuideLayout audience="SYSTEM GUIDE" title="What happens behind the scenes." intro="EduGuard connects an uploaded document to the right workspace tool through a document-processing and retrieval workflow. This guide explains the stages in plain language." sections={[
    { title: "From file to searchable material", steps: [
      { title: "The browser uploads the selected file", text: "Dropping a file or choosing it in the file picker starts the upload immediately. The interface reports upload and indexing progress so you can tell when the material is ready." },
      { title: "Text is extracted", text: "The document ingestion service reads supported text and PDF content. Image files can use OCR when an OCR engine is available. Scanned or low-quality pages may produce incomplete text." },
      { title: "Text is split into overlapping passages", text: "Long documents are divided into smaller passages with a little overlap between neighboring passages. This helps keep context near passage boundaries. The current service config uses 120-unit chunks with 25 units of overlap; the unit follows the ingestor’s text splitter." },
      { title: "An index is prepared for retrieval", text: "The passages are encoded and stored in a search index associated with the active document/session. When a user asks about the material, EduGuard can retrieve passages related to that request instead of sending an entire long document every time." },
    ]},
    { title: "From a prompt to a response", steps: [
      { title: "The selected tool determines the task", text: "The workspace routes the prompt to the appropriate capability: question answering, summarization, Bloom classification, rewriting, wording improvement, or consultation." },
      { title: "Relevant context is added when appropriate", text: "Material-aware requests search the index for relevant passages and provide them to the model as context. For example, asking for question 3’s Bloom level from an uploaded PDF asks the system to find the question in the document before classifying it." },
      { title: "A model generates the answer", text: "The local desktop setup is designed to run its AI components on the device. The promotional site itself is a guide and download page; it does not process uploaded documents or host the desktop model." },
      { title: "The UI shows the result for review", text: "The workspace presents the answer or generated question. Teachers and students should check important claims against the source material and use their judgment before relying on generated classifications or drafts." },
    ]},
    { title: "Privacy and practical limits", steps: [
      { title: "Local-first depends on the installed build", text: "In the supported local desktop setup, document processing and model inference are intended to remain on the machine. Confirm the settings and release documentation for the build you are using; this marketing site is not the local application." },
      { title: "Extraction quality affects answers", text: "A PDF with selectable text usually extracts more reliably than a scan. OCR, unusual layouts, tables, handwriting, and image quality can affect what EduGuard can read. If a question is missed, try a clearer file or paste the relevant text." },
      { title: "Retrieval can miss context", text: "The search step selects passages that appear relevant, so a broad or ambiguous prompt may not retrieve the right section. Specify a question number, topic, page, or desired output, and verify that extracted wording is correct." },
    ]},
  ]} previous={{ href: "/guide/teacher", label: "Teacher guide" }} next={{ href: "/", label: "EduGuard home" }} />;
}
