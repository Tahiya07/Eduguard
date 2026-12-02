import GuideLayout from "../guide-layout";

export default function StudentGuide() {
  return <GuideLayout audience="STUDENT GUIDE" title="Study with your own material." intro="The Student workspace is for learning, clarification, and review. Add course material once, then ask natural follow-up questions about it or request a summary." sections={[
    { title: "Open the workspace and add material", steps: [
      { title: "Choose Student", text: "From the EduGuard app navigation, open Student to reach the learning workspace. The demo opens directly without an access code." },
      { title: "Drop a file into the upload area", text: "Drag a supported PDF, TXT, or Markdown file onto the drop area, or click it and select a file. Upload begins automatically; there is no separate Add file step. Image files such as JPG and PNG can also be uploaded for text extraction where OCR is available." },
      { title: "Wait for indexing to finish", text: "EduGuard extracts readable text, divides it into overlapping passages, and prepares those passages for search. Wait for the upload/indexing status to complete before asking about that material." },
    ]},
    { title: "Ask, summarize, and follow up", steps: [
      { title: "Ask a question", text: "Use Ask a question and phrase requests normally: “Explain the difference between mitosis and meiosis using my notes.” When your material is available, relevant passages are supplied as context for the answer." },
      { title: "Request a summary", text: "Select Summarize text and paste a passage, or ask to summarize your uploaded notes/document. You can specify the length or focus, for example “Summarize the causes in five bullet points.”" },
      { title: "Continue the conversation", text: "Ask a follow-up such as “Can you give an example?” or “Which part of the notes supports that?” The current conversation and indexed notes help maintain context. Use the clear/remove controls when you want to start fresh or remove material." },
      { title: "Use the keyboard controls", text: "In the question composer, Enter sends and Shift+Enter adds a new line. In the summary composer, Ctrl+Enter submits." },
    ]},
    { title: "Get better study answers", steps: [
      { title: "Name the source and task", text: "Tell EduGuard whether to use your uploaded notes, explain a concept, make a comparison, or create practice questions. For example: “Using the uploaded chapter, make three recall questions and one application question.”" },
      { title: "Check answers against your course", text: "AI answers can be incomplete. Use cited/source material when shown and compare key details with your class notes, textbook, or teacher's instructions." },
    ]},
  ]} previous={{ href: "/", label: "EduGuard home" }} next={{ href: "/guide/teacher", label: "Teacher guide" }} />;
}
