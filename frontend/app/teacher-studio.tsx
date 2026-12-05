"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ComponentType, KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import VideoHero from "./video-hero";
import type { HeroClip } from "./video-hero";
import { clearSession } from "./session";
import ErrorModal, { errorTitle } from "./error-modal";
import { type OperationProgress, useOperationProgress } from "./operation-progress";
import FilePicker from "./file-picker";
import AnswerContent from "./answer-content";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function apiFetch(
  input: RequestInfo | URL,
  init?: RequestInit,
  retries = 12,
): Promise<Response> {
  let lastError: unknown;

  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const response = await fetch(input, init);

      // Backend is alive. Return the response normally.
      return response;
    } catch (error) {
      lastError = error;
      if (init?.signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) throw error;

      if (attempt === retries) {
        throw lastError;
      }

      // Backend may still be initializing. Wait progressively,
      // but never block the UI itself.
      await new Promise<void>((resolve, reject) => {
        const signal = init?.signal;
        const timeout = window.setTimeout(() => {
          signal?.removeEventListener("abort", abort);
          resolve();
        }, Math.min(1000 + attempt * 500, 3000));
        const abort = () => {
          window.clearTimeout(timeout);
          reject(new DOMException("The operation was cancelled.", "AbortError"));
        };
        if (signal?.aborted) abort();
        else signal?.addEventListener("abort", abort, { once: true });
      });
    }
  }

  throw lastError;
}

function createOperation() {
  return { id: crypto.randomUUID(), controller: new AbortController() };
}

function cancelBackendOperation(operation: { id: string; controller: AbortController } | null, token: string) {
  if (!operation) return;
  operation.controller.abort();
  void fetch(`${API}/operations/cancel?operation_id=${encodeURIComponent(operation.id)}`, {
    method: "POST",
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  }).catch(() => {
    // The local operation may have already completed; closing the UI is still immediate.
  });
}

function useElapsed(active: boolean) {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (!active) {
      setElapsed(0);
      return;
    }

    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - start) / 1000));
    }, 250);

    return () => window.clearInterval(id);
  }, [active]);

  return elapsed;
}

function formatDuration(seconds: number) {
  const safe = Math.max(0, Math.floor(seconds));
  if (safe < 60) return `${safe} sec`;
  const minutes = Math.ceil(safe / 60);
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} hr ${minutes % 60} min`;
}

type LocalTrainingState = {
  state: "idle" | "running" | "complete" | "failed";
  step?: number;
  total?: number;
  message?: string | null;
  error?: string | null;
  estimated_seconds?: number;
  estimated_remaining_seconds?: number;
  elapsed_seconds?: number;
  result?: { promoted?: boolean; base_accuracy?: number; candidate_accuracy?: number; message?: string } | null;
};

type Bloom = { level: string; confidence: number };
type DocumentBloomResult = { number: number; part?: string; question: string; level: string; confidence: number; source: string; page?: number | null };
type Moderation = {
  bloom_level: string;
  target_higher_level: string;
  reason: string;
  higher_level_rewrite: string;
};

type LoadingProps = {
  label: string;
  hint?: string;
  success?: boolean;
  successMessage?: string;
  finalElapsed?: number;
  showGame?: boolean;
  onCancel?: () => void;
  progress?: OperationProgress | null;
};

type Action = "classify" | "moderate" | "linguistic" | "target-rewrite" | "qa" | "summary" | "consult";
type ToolId = "classify" | "rewrite" | "linguistic" | "summary" | "qa" | "consult";
type ConsultMessage = { role: "user" | "assistant"; content: string; sources?: { source?: string; page?: number }[] };

const BLOOM_LEVELS = [
  { level: "Remember", code: "C1", hint: "Recall facts and terms" },
  { level: "Understand", code: "C2", hint: "Explain ideas in own words" },
  { level: "Apply", code: "C3", hint: "Use knowledge in a new case" },
  { level: "Analyze", code: "C4", hint: "Break down, compare, relate" },
  { level: "Evaluate", code: "C5", hint: "Judge and justify a position" },
  { level: "Create", code: "C6", hint: "Design or produce something new" },
] as const;

const TEACHER_CLIPS: HeroClip[] = [
  { src: "/teacher-moderation-workflow.mp4", title: "Moderation workflow", caption: "Check a level, rewrite it, confirm the result." },
  { src: "/mechanism-teacher-workflow.mp4", title: "Teacher workflow", caption: "How the tools fit into exam preparation." },
  { src: "/mechanism-privacy-guard.mp4", title: "Privacy guard", caption: "Protected material stays with teachers." },
  { src: "/mechanism-local-university.mp4", title: "Runs locally", caption: "Every model runs on this computer, offline." },
];

function scrollToId(id: string, focusId?: string) {
  const el = document.getElementById(id);
  if (el instanceof HTMLDetailsElement) el.open = true;
  el?.scrollIntoView({ behavior: "smooth", block: "start" });
  if (focusId) window.setTimeout(() => document.getElementById(focusId)?.focus({ preventScroll: true }), 350);
}

// One tool = one clear job, one input meaning, one primary button.
const TOOLS: {
  id: ToolId;
  label: string;
  action: Action;
  needsClassifier: boolean;
  intro: string;
  inputLabel: string;
  placeholder: string;
  hint: string;
}[] = [
  {
    id: "classify",
    label: "Check Bloom level",
    action: "classify",
    needsClassifier: true,
    intro: "Classify a question, or ask for numbered questions and their Bloom levels from an uploaded PDF.",
    inputLabel: "Question or request about your uploaded PDF",
    placeholder: "e.g. From the PDF, list the Bloom level of question no. 3 — or list every question and its level.",
    hint: "You can enter one question or ask for a numbered question / all questions from an uploaded PDF.",
  },
  {
    id: "rewrite",
    label: "Rewrite to a level",
    action: "target-rewrite",
    needsClassifier: false,
    intro: "Rewrite a question so it tests a different Bloom level while keeping the same topic.",
    inputLabel: "Question to rewrite",
    placeholder: "e.g. List the seven layers of the OSI model.",
    hint: "Then pick the level you want below.",
  },
  {
    id: "linguistic",
    label: "Improve wording",
    action: "linguistic",
    // The wording endpoint uses the local generator only; the Bloom classifier
    // is not part of this operation and must not disable its button.
    needsClassifier: false,
    intro: "Make a question clearer and grammatically correct without changing what it asks.",
    inputLabel: "Question to improve",
    placeholder: "e.g. explain how do a stack and queue differs in there order of removing items",
    hint: "The meaning and the Bloom level stay the same.",
  },
  {
    id: "summary",
    label: "Summarize text",
    action: "summary",
    needsClassifier: false,
    intro: "Get a short, faithful summary of academic text such as lecture notes or a textbook section.",
    inputLabel: "Text to summarize",
    placeholder: "Paste a passage, lecture notes or a textbook section…",
    hint: "To summarize a whole file instead, add it under “Reference material” above and type “Summarize the document”.",
  },
  {
    id: "qa",
    label: "Ask questions",
    action: "qa",
    needsClassifier: false,
    intro: "Ask a subject question and get a concise answer from the local model.",
    inputLabel: "Your question",
    placeholder: "e.g. What is the purpose of normalization in database design?",
    hint: "Ask for an answer, or explicitly request a Bloom-level practice question based on your uploaded notes. Without material, the local model uses general knowledge.",
  },
  {
    id: "consult",
    label: "Consult",
    action: "consult",
    needsClassifier: false,
    intro: "Discuss your material and get help planning, drafting or refining assessment questions. Ask how the six Bloom levels shape a question and which action verbs may fit. A draft is not automatically classified or changed to another level.",
    inputLabel: "Your message",
    placeholder: "e.g. Help me draft an Evaluate-level question about this topic from my notes, and explain why it calls for evaluation.",
    hint: "After drafting, you can choose Check Bloom level or Rewrite to a level. Select whether Consult may also use general knowledge; uploaded material remains local.",
  },
];

function TeacherStudio({ token, LoadingComponent }: { token: string; LoadingComponent: ComponentType<LoadingProps> }) {
  const [q, setQ] = useState("");
  const [tool, setTool] = useState<ToolId>("classify");
  const [bloom, setBloom] = useState<Bloom | null>(null);
  const [documentBloomResults, setDocumentBloomResults] = useState<DocumentBloomResult[]>([]);
  const [documentBloomTruncated, setDocumentBloomTruncated] = useState(false);
  const [mod, setMod] = useState<Moderation | null>(null);
  const [linguisticMod, setLinguisticMod] = useState<{ original: string; improved: string } | null>(null);
  const [targetRewrite, setTargetRewrite] = useState<{
    original: string;
    rewritten: string;
    target_level: string;
    verified_level?: string | null;
    attempts?: number;
  } | null>(null);
  const [targetLevel, setTargetLevel] = useState("Analyze");
  // Teacher-confirmed Bloom level, saved on this machine for federated training rounds.
  const [confirmLevel, setConfirmLevel] = useState("");
  const [labelNote, setLabelNote] = useState("");
  const [labelSaving, setLabelSaving] = useState(false);
  const [trainingOffer, setTrainingOffer] = useState<{ milestone: number; label_count: number; threshold: number; estimated_seconds: number; levels_present: string[] } | null>(null);
  const [showTrainingModal, setShowTrainingModal] = useState(false);
  const [localTraining, setLocalTraining] = useState<LocalTrainingState | null>(null);
  const [trainingStarting, setTrainingStarting] = useState(false);
  const [flCoordinator, setFlCoordinator] = useState("");
  const [flDisplayName, setFlDisplayName] = useState("");
  const [flInvitation, setFlInvitation] = useState("");
  const [flClientId, setFlClientId] = useState("");
  const [flStatus, setFlStatus] = useState<Record<string, any> | null>(null);
  const [flLocalCoordinatorStatus, setFlLocalCoordinatorStatus] = useState<Record<string, any> | null>(null);
  const [flMessage, setFlMessage] = useState("");
  const [flBusy, setFlBusy] = useState("");
  const [flTrainingState, setFlTrainingState] = useState("");
  const [flQuorum, setFlQuorum] = useState(2);
  const [answer, setAnswer] = useState("");
  const [consultMessages, setConsultMessages] = useState<ConsultMessage[]>([]);
  const [consultKnowledgeMode, setConsultKnowledgeMode] = useState<"material_only" | "material_and_general">("material_and_general");
  const [summary, setSummary] = useState("");
  const [busy, setBusy] = useState("");
  const operationController = useRef<ReturnType<typeof createOperation> | null>(null);
  const currentOperationId = useCallback(() => operationController.current?.id, []);
  const progress = useOperationProgress(API, token, currentOperationId, !!busy);
  const resultsRef = useRef<HTMLElement>(null);
  const cancelOperation = useCallback(() => {
    const active = operationController.current;
    operationController.current = null;
    cancelBackendOperation(active, token);
    setBusy("");
    setSuccess({ show: false, message: "", elapsed: 0 });
  }, [token]);
  const [error, setError] = useState("");
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [materials, setMaterials] = useState<{ id: string; name: string }[]>([]);
  const [success, setSuccess] = useState<{ show: boolean; message: string; elapsed: number }>({ show: false, message: "", elapsed: 0 });
  const operationElapsed = useElapsed(!!busy);
  const [classifierLoaded, setClassifierLoaded] = useState(false);
  const [classifierFailed, setClassifierFailed] = useState(false);
  const [classifierLoading, setClassifierLoading] = useState(false);
  const classifierLoadPromise = useRef<Promise<boolean> | null>(null);

  useEffect(() => {
    if (!token) return;
    let live = true;
    void apiFetch(`${API}/documents?scope=public`, {
      headers: { Authorization: `Bearer ${token}` },
    }, 1).then((response) => response.json()).then((result) => {
      if (live && Array.isArray(result.documents)) setMaterials(result.documents);
    }).catch(() => undefined);
    return () => { live = false; };
  }, [token]);

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("eduguard-federated-client-v1") || "{}");
      setFlCoordinator(saved.coordinator_url || "");
      setFlDisplayName(saved.display_name || "");
      setFlClientId(saved.client_id || "");
    } catch { /* A damaged optional federation setting can be re-entered here. */ }
  }, []);

  useEffect(() => {
    if (!token) return;
    let live = true;
    const refresh = async () => {
      try {
        const localResponse = await apiFetch(`${API}/federated/v1/status`, { headers: { Authorization: `Bearer ${token}` } }, 1);
        const localResult = await localResponse.json();
        if (localResponse.ok && live) setFlLocalCoordinatorStatus(localResult);
        if (flClientId && flCoordinator) {
          const remoteResponse = await apiFetch(`${API}/federated/v1/client/remote-status`, { headers: { Authorization: `Bearer ${token}` } }, 1);
          const remoteResult = await remoteResponse.json();
          if (remoteResponse.ok && live) setFlStatus(remoteResult);
        } else if (localResponse.ok && live) setFlStatus(localResult);
      } catch { /* Live federation is optional and does not affect local tools. */ }
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 8000);
    return () => { live = false; window.clearInterval(timer); };
  }, [token, flCoordinator, flClientId]);

  async function federatedRequest(path: string, method = "POST", body?: Record<string, unknown>) {
    const response = await apiFetch(`${API}/federated/v1${path}`, {
      method,
      headers: { Authorization: `Bearer ${token}`, ...(body ? { "Content-Type": "application/json" } : {}) },
      ...(body ? { body: JSON.stringify(body) } : {}),
    }, 2);
    const result = await response.json();
    if (!response.ok) throw Error(result.detail || "Federated operation could not complete.");
    return result;
  }

  function saveFederatedClient(fields: Record<string, string>) {
    localStorage.setItem("eduguard-federated-client-v1", JSON.stringify(fields));
  }

  async function registerFederatedClient() {
    setFlBusy("register"); setFlMessage("");
    try {
      const endpoint = flCoordinator.trim().replace(/\/$/, "");
      if (!endpoint.startsWith("https://") && !/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(endpoint)) {
        throw Error("Use an HTTPS coordinator URL for remote registration.");
      }
      const response = await apiFetch(`${endpoint}/federated/v1/register`, {
        method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({ display_name: flDisplayName, invitation_key: flInvitation }),
      }, 2);
      const result = await response.json();
      if (!response.ok) throw Error(result.detail || "Client registration failed.");
      const localResponse = await apiFetch(`${API}/federated/v1/client/config`, {
        method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({ coordinator_url: endpoint, client_id: result.client_id, client_token: result.client_token }),
      }, 1);
      const localResult = await localResponse.json();
      if (!localResponse.ok) throw Error(localResult.detail || "Could not securely save the client token on this computer.");
      setFlClientId(result.client_id); setFlInvitation("");
      saveFederatedClient({ coordinator_url: flCoordinator, display_name: flDisplayName,
        client_id: result.client_id });
      setFlMessage(`Registered as ${result.client_id}. Its client token is stored in this computer’s local EduGuard data folder and is not saved in browser storage.`);
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function startFederatedRound() {
    setFlBusy("round"); setFlMessage("");
    try {
      const result = await federatedRequest("/round/start", "POST", { min_clients: flQuorum, timeout_seconds: 86400 });
      setFlMessage(`Round ${result.round_id} opened for ${result.participants.length} registered clients.`);
      const current = await federatedRequest("/status", "GET"); setFlLocalCoordinatorStatus(current); if (!flClientId) setFlStatus(current);
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function runFederatedLocalTraining() {
    setFlBusy("training"); setFlMessage("");
    try {
      const result = await federatedRequest("/client/train", "POST", {
        coordinator_url: flCoordinator, client_id: flClientId,
      });
      setFlTrainingState(result.state || "running");
      setFlMessage(result.message || "Local federated training started.");
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function submitFederatedUpdate() {
    setFlBusy("submit"); setFlMessage("");
    try {
      const result = await federatedRequest("/client/submit", "POST", {
        coordinator_url: flCoordinator, client_id: flClientId,
      });
      setFlTrainingState(result.state || "complete");
      setFlMessage(result.message || "Model update submitted.");
      await refreshFederatedStatus();
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function aggregateFederatedRound() {
    setFlBusy("aggregate"); setFlMessage("Evaluation runs on the coordinator using its validation set; the final test set stays reserved.");
    try {
      const result = await federatedRequest("/round/aggregate");
      const pct = Math.round((result.candidate?.accuracy || 0) * 100);
      setFlMessage(`Evaluation ${result.passed ? "passed" : "rejected"}: candidate accuracy ${pct}%.`);
      const current = await federatedRequest("/status", "GET"); setFlLocalCoordinatorStatus(current); if (!flClientId) setFlStatus(current);
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function approveFederatedCandidate() {
    setFlBusy("approve"); setFlMessage("");
    try {
      const result = await federatedRequest("/round/approve");
      setFlMessage(`Global model v${result.model_version} approved. The coordinator’s classifier will use it; clients can synchronize when ready.`);
      const current = await federatedRequest("/status", "GET"); setFlLocalCoordinatorStatus(current); if (!flClientId) setFlStatus(current);
      setClassifierLoaded(false);
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function rejectFederatedCandidate() {
    setFlBusy("reject"); setFlMessage("");
    try {
      const result = await federatedRequest("/round/reject", "POST", { reason: "Teacher declined promotion after review." });
      setFlMessage(`Candidate for round ${result.round_id} was rejected by the teacher; the active global model was not changed.`);
      const current = await federatedRequest("/status", "GET"); setFlLocalCoordinatorStatus(current); if (!flClientId) setFlStatus(current);
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function synchronizeFederatedModel() {
    setFlBusy("sync"); setFlMessage("Downloading and checking the approved model on this computer…");
    try {
      const result = await federatedRequest("/client/sync", "POST", {
        coordinator_url: flCoordinator, client_id: flClientId,
      });
      setFlMessage(`Synchronized approved global model v${result.model_version} and activated its local checkpoint.`);
      setClassifierLoaded(false);
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
    finally { setFlBusy(""); }
  }

  async function refreshFederatedStatus() {
    try {
      const localStatus = await federatedRequest("/status", "GET");
      setFlLocalCoordinatorStatus(localStatus);
      if (flClientId && flCoordinator) {
        const response = await apiFetch(`${API}/federated/v1/client/remote-status`, {
          headers: { Authorization: `Bearer ${token}` },
        }, 1);
        const result = await response.json();
        if (!response.ok) throw Error(result.detail || "Could not read coordinator round status.");
        setFlStatus(result);
      } else {
        setFlStatus(localStatus);
      }
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
  }

  const pollFederatedClientTraining = useCallback(async () => {
    try {
      const response = await apiFetch(`${API}/federated/v1/client/training`, { headers: { Authorization: `Bearer ${token}` } }, 1);
      const result = await response.json();
      if (!response.ok) throw Error(result.detail || "Could not read local federated training status.");
      setFlTrainingState(result.state || "");
      if (result.state === "running") setFlMessage(result.message || "Local federated training is running.");
      else if (result.state === "update_ready") setFlMessage(`Update ready for round ${result.result?.round_id}: ${result.result?.examples} local examples, SHA-256 ${result.result?.update_sha256}. Review it, then submit when ready.`);
      else if (result.state === "complete") setFlMessage(result.message || "Update submitted successfully.");
      else if (result.state === "failed") setFlMessage(result.error || "Federated training failed.");
    } catch (error) { setFlMessage(String(error).replace("Error: ", "")); }
  }, [token]);

  useEffect(() => {
    void pollFederatedClientTraining();
  }, [pollFederatedClientTraining]);

  useEffect(() => {
    if (flTrainingState !== "running") return;
    const timer = window.setInterval(() => void pollFederatedClientTraining(), 2000);
    void pollFederatedClientTraining();
    return () => window.clearInterval(timer);
  }, [flTrainingState, pollFederatedClientTraining]);

  useEffect(() => {
    if (!token) return;
    void apiFetch(`${API}/teacher/federated/training`, {
      headers: { Authorization: `Bearer ${token}` },
    }, 1).then((response) => response.json()).then((state) => {
      setLocalTraining(state);
      if (state.state === "running") setShowTrainingModal(true);
      if (state.state === "complete" && state.result?.promoted) setClassifierLoaded(true);
    }).catch(() => undefined);
  }, [token]);

  useEffect(() => {
    if (localTraining?.state !== "running") return;
    let live = true;
    const poll = async () => {
      try {
        const response = await apiFetch(`${API}/teacher/federated/training`, {
          headers: { Authorization: `Bearer ${token}` },
        }, 1);
        const result = await response.json();
        if (response.ok && live) {
          setLocalTraining(result);
          if (result.state === "complete") {
            setClassifierLoaded(true);
            setLabelNote(result.result?.message || "Local classifier training finished.");
          } else if (result.state === "failed") {
            setLabelNote(result.error || "Local classifier training failed.");
          }
        }
      } catch { /* Keep the latest progress visible while a local poll retries next second. */ }
    };
    const timer = window.setInterval(() => void poll(), 1000);
    void poll();
    return () => { live = false; window.clearInterval(timer); };
  }, [localTraining?.state, token]);

  const loadBloomClassifier = useCallback(async (showError = true): Promise<boolean> => {
    if (classifierLoaded) return true;
    if (classifierLoadPromise.current) return classifierLoadPromise.current;
    // Load silently in the background; do not replace or block the teacher UI.
    setClassifierFailed(false);
    setClassifierLoading(true);
    const request = (async () => {
      try {
        const response = await apiFetch(`${API}/models/load-bloom`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
        });
        const result = await response.json();
        if (!response.ok) throw Error(result.detail || "The teacher Bloom classifier could not be loaded.");
        setClassifierLoaded(true);
        return true;
      } catch (e) {
        // Background preload stays quiet; an explicit use or retry reports failures.
        setClassifierFailed(true);
        if (showError) setError(String(e).replace("Error: ", ""));
        return false;
      }
    })();
    classifierLoadPromise.current = request;
    try {
      return await request;
    } finally {
      classifierLoadPromise.current = null;
      setClassifierLoading(false);
    }
  }, [classifierLoaded, token]);

  // Warm teacher models as the workspace appears, without blocking the UI.
  useEffect(() => {
    if (!token) return;
    let live = true;
    void (async () => {
      if (!classifierLoaded) await loadBloomClassifier(false);
      if (!live) return;
      try {
        await apiFetch(`${API}/models/load-retrieval`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
        });
      } catch { /* Retrieval remains available through its normal lazy-load path. */ }
    })();
    return () => { live = false; };
  }, [token, classifierLoaded, loadBloomClassifier]);

  // Q&A and summaries use the local language model directly.
  function selectTool(nextTool: ToolId) {
    setTool(nextTool);
  }

  function clearOutputs() {
    setBloom(null);
    setDocumentBloomResults([]);
    setDocumentBloomTruncated(false);
    setConfirmLevel("");
    setLabelNote("");
    setMod(null);
    setLinguisticMod(null);
    setTargetRewrite(null);
    setAnswer("");
    setSummary("");
    setError("");
    setSuccess({ show: false, message: "", elapsed: 0 });
  }

  // Previous results describe the previous text, so clear them when the text changes.
  const handleQuestionChange = (newQuestion: string) => {
    setQ(newQuestion);
    clearOutputs();
  };

  const handleTargetLevelSelect = (level: string) => {
    setTargetLevel(level);
    setTargetRewrite(null);
    setError("");
  };

  async function req(path: string, body: object) {
    const active = operationController.current;
    const r = await apiFetch(`${API}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
        ...(active ? { "X-Operation-ID": active.id } : {}),
      },
      body: JSON.stringify(body),
      signal: active?.controller.signal,
    });
    const d = await r.json();
    if (r.status === 401) {
      clearSession();  // returns to the access-code screen
      throw Error("Your session expired. Please enter your access code again.");
    }
    if (!r.ok) throw Error(d.detail || "The local service could not complete this request.");
    return d;
  }

  async function saveConfirmedLevel(predicted: string) {
    const chosen = confirmLevel || predicted;
    if (!q.trim() || !chosen) return;
    setLabelSaving(true);
    setLabelNote("");
    try {
      const r = await apiFetch(`${API}/teacher/exam/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({
          question: q,
          decision: "approved",
          bloom_level: chosen,
          predicted_level: predicted,
          predicted_confidence: bloom?.confidence ?? null,
        }),
      });
      const d = await r.json();
      if (!r.ok) throw Error(d.detail || "Could not save the confirmed level.");
      if (d.training_offer) {
        setTrainingOffer(d.training_offer);
        setShowTrainingModal(true);
      }
      setLabelNote(
        d.saved_for_federated_training
          ? `Saved on this computer only (${d.local_label_count} confirmed questions).${d.training_offer ? " Your local training threshold is reached." : ""}`
          : "Review recorded. Label collection is turned off on this computer.",
      );
    } catch (e) {
      setLabelNote(e instanceof Error ? e.message : "Could not save the confirmed level.");
    } finally {
      setLabelSaving(false);
    }
  }

  async function startLocalTraining() {
    setTrainingStarting(true);
    setTrainingOffer(null);
    setShowTrainingModal(true);
    try {
      const response = await apiFetch(`${API}/teacher/federated/training/start`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
      }, 1);
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Could not start local classifier training.");
      setLocalTraining(result);
      setShowTrainingModal(true);
    } catch (reason) {
      setLocalTraining({ state: "failed", error: String(reason).replace("Error: ", "") });
    } finally {
      setTrainingStarting(false);
    }
  }

  async function run(action: Action, explicitTargetLevel?: string) {
    // Target rewrites no longer use classifier re-scoring, so they can run while the classifier loads.
    const requiresClassifier = action === "classify" || action === "moderate";
    if (!q.trim() || (requiresClassifier && !classifierLoaded)) return;

    clearOutputs();

    const labels = {
      classify: "Classifying the question",
      moderate: "Preparing moderation guidance",
      linguistic: "Improving question quality",
      "target-rewrite": "Rewriting to target level",
      qa: "Loading the local model and writing a reply",
      summary: "Preparing a local summary",
      consult: "Consulting your material",
    } as const;

    const successMessages = {
      classify: "Bloom level classified",
      moderate: "Moderated and rewritten",
      linguistic: "Question improved",
      "target-rewrite": "Question rewritten",
      qa: "Answered the question",
      summary: "Summarized the content",
      consult: "Consult reply ready",
    } as const;

    const operation = createOperation();
    operationController.current = operation;
    setBusy(labels[action]);

    try {
      if (action === "classify") {
        const d = await req("/teacher/exam/classify", { question: q });
        if (d.document_classification && Array.isArray(d.items)) {
          setDocumentBloomResults(d.items);
          setDocumentBloomTruncated(!!d.truncated);
          setSuccess({ show: true, message: `Classified ${d.items.length} question${d.items.length === 1 ? "" : "s"}`, elapsed: operationElapsed });
        } else {
          setBloom({ level: d.level, confidence: d.confidence });
          setSuccess({ show: true, message: successMessages.classify, elapsed: operationElapsed });
        }
      }
      if (action === "moderate") {
        const d = await req("/teacher/exam/moderate", { question: q });
        setBloom({ level: d.bloom.level, confidence: d.bloom.confidence });
        setMod(d.moderation);
        setSuccess({ show: true, message: successMessages.moderate, elapsed: operationElapsed });
      }
      if (action === "linguistic") {
        const d = await req("/teacher/exam/linguistic-moderate", { question: q });
        setLinguisticMod({ original: d.original, improved: d.improved });
        setSuccess({ show: true, message: successMessages.linguistic, elapsed: operationElapsed });
      }
      if (action === "target-rewrite") {
        const effectiveTargetLevel = explicitTargetLevel || targetLevel;
        const d = await req("/teacher/exam/target-rewrite", { question: q, target_level: effectiveTargetLevel });

        if (!d.rewritten) {
          setError(d.error || "Could not generate a rewrite.");
          setTargetRewrite(null);
        } else {
          setTargetRewrite({
            original: d.original,
            rewritten: d.rewritten,
            target_level: d.target_level,
            verified_level: d.verified_level ?? null,
            attempts: d.attempts ?? 1,
          });
          setSuccess({ show: true, message: successMessages["target-rewrite"], elapsed: operationElapsed });
        }
      }
      if (action === "qa") {
        const d = await req("/qa", { question: q, scope: "public", top_k: 4 });
        setAnswer(d.answer);
        setSuccess({ show: true, message: successMessages.qa, elapsed: operationElapsed });
      }
      if (action === "consult") {
        const userMessage = q.trim();
        const d = await req("/teacher/consult", {
          question: userMessage,
          scope: "public",
          top_k: 6,
          history: consultMessages.slice(-8).map(({ role, content }) => ({ role, content })),
          knowledge_mode: consultKnowledgeMode,
        });
        const additions: ConsultMessage[] = [
          { role: "user", content: userMessage },
          { role: "assistant", content: d.answer, sources: d.sources ?? [] },
        ];
        setConsultMessages((previous) => [...previous, ...additions].slice(-8));
        setQ("");
        setSuccess({ show: true, message: successMessages.consult, elapsed: operationElapsed });
      }
      if (action === "summary") {
        const d = await req("/summarize", { question: q, scope: "public", top_k: 4 });
        setSummary(d.answer);
        setSuccess({ show: true, message: successMessages.summary, elapsed: operationElapsed });
      }
      // Bring the result into view on smaller screens.
      window.setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    } catch (e) {
      if (operationController.current === operation && !(e instanceof DOMException && e.name === "AbortError")) setError(String(e).replace("Error: ", ""));
    } finally {
      const stillCurrent = operationController.current === operation;
      if (stillCurrent) operationController.current = null;
      const finalElapsed = operationElapsed;
      if (stillCurrent) setBusy("");
      if (stillCurrent && successMessages[action] && !operation.controller.signal.aborted) {
        setSuccess(prev => ({ ...prev, elapsed: finalElapsed }));
        setTimeout(() => setSuccess({ show: false, message: "", elapsed: 0 }), 2000);
      }
    }
  }

  async function clearNotes() {
    setError("");
    try {
      const r = await apiFetch(`${API}/documents/clear?scope=public`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
      });
      if (r.status === 401) {
        clearSession();
        throw Error("Your session expired. Please enter your access code again.");
      }
      if (!r.ok) throw Error("Could not remove the material. Please try again.");
      setMaterials([]);
      setSuccess({ show: true, message: "Material removed", elapsed: 0 });
      setTimeout(() => setSuccess({ show: false, message: "", elapsed: 0 }), 1500);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function index() {
    if (!text.trim()) return;
    const operation = createOperation();
    operationController.current = operation;
    setBusy("Indexing your material");
    setError("");
    setSuccess({ show: false, message: "", elapsed: 0 });
    try {
      await req("/documents/index", {
        text,
        name: "study-notes",
        scope: "public",
        content_type: "study_material",
      });
      setMaterials((m) => [...m, { id: crypto.randomUUID(), name: `Pasted text (${text.trim().split(/\s+/).length} words)` }]);
      setText("");
      setSuccess({ show: true, message: "Indexing complete", elapsed: operationElapsed });
    } catch (e) {
      if (operationController.current === operation && !(e instanceof DOMException && e.name === "AbortError")) setError(String(e).replace("Error: ", ""));
    } finally {
      const stillCurrent = operationController.current === operation;
      if (stillCurrent) operationController.current = null;
      const finalElapsed = operationElapsed;
      if (stillCurrent) {
        setBusy("");
        if (!operation.controller.signal.aborted) setSuccess(prev => ({ ...prev, elapsed: finalElapsed }));
        setTimeout(() => setSuccess({ show: false, message: "", elapsed: 0 }), 2000);
      }
    }
  }

  async function upload(selectedFile: File) {
    const operation = createOperation();
    operationController.current = operation;
    setBusy("Uploading and indexing your file");
    setError("");
    setSuccess({ show: false, message: "", elapsed: 0 });
    try {
      const f = new FormData();
      f.set("file", selectedFile);
      f.set("scope", "public");
      f.set("content_type", "study_material");
      const r = await apiFetch(`${API}/documents/upload`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "X-Operation-ID": operation.id },
        body: f,
        signal: operation.controller.signal,
      });
      if (r.status === 401) {
        clearSession();
        throw Error("Your session expired. Please enter your access code again.");
      }
      if (!r.ok) {
        // Show the service's own reason (e.g. OCR missing) instead of a generic message.
        const detail = await r.json().then((d) => d?.detail).catch(() => null);
        throw Error(detail || "Upload failed. Supported files: PDF, TXT, MD, CSV, JPG and PNG.");
      }
      setMaterials((m) => [...m, { id: crypto.randomUUID(), name: selectedFile.name }]);
      setFile(null);
      setSuccess({ show: true, message: "Indexing complete", elapsed: operationElapsed });
    } catch (e) {
      if (operationController.current === operation && !(e instanceof DOMException && e.name === "AbortError")) setError(String(e).replace("Error: ", ""));
    } finally {
      const stillCurrent = operationController.current === operation;
      if (stillCurrent) operationController.current = null;
      const finalElapsed = operationElapsed;
      if (stillCurrent) {
        setBusy("");
        if (!operation.controller.signal.aborted) setSuccess(prev => ({ ...prev, elapsed: finalElapsed }));
        setTimeout(() => setSuccess({ show: false, message: "", elapsed: 0 }), 2000);
      }
    }
  }

  const activeTool = TOOLS.find((t) => t.id === tool) ?? TOOLS[0];
  const waitingForClassifier = activeTool.needsClassifier && !classifierLoaded;
  const canRun = !busy && !!q.trim();
  const primaryLabel = classifierLoading && waitingForClassifier
    ? "Loading Bloom classifier…"
    : tool === "rewrite" ? `Rewrite to ${targetLevel}` : activeTool.label;
  const runActiveTool = () => {
    if (!canRun) return;
    if (activeTool.needsClassifier && !classifierLoaded) {
      setBusy("Loading Bloom classifier");
      void loadBloomClassifier().then((loaded) => {
        setBusy("");
        if (loaded) void run(activeTool.action);
      });
      return;
    }
    void run(activeTool.action);
  };
  const onQuestionKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      runActiveTool();
    }
  };

  const level = mod?.bloom_level || bloom?.level;
  const hasResults = !!(level || documentBloomResults.length || mod || linguisticMod || targetRewrite?.rewritten || answer || summary || consultMessages.length);
  const loadingHint =
    busy === "Classifying the question" || busy === "Preparing moderation guidance"
      ? "Reviewing the question against local Bloom guidance."
      : "Your local model is preparing a grounded response.";
  const showSuccess = success.show && !busy;
  const classifierStatus = classifierLoaded
    ? { cls: "ready", text: "Bloom classifier ready" }
    : classifierFailed
      ? { cls: "error", text: "Bloom classifier unavailable" }
      : classifierLoading
        ? { cls: "", text: "Loading Bloom classifier…" }
        : { cls: "", text: "Bloom classifier will load in the background" };

  return (
    <main className="page-wrap fade-in teacher-workspace">
      <VideoHero
        eyebrow="Protected moderation studio"
        title={<>Question moderation,<br /><span>with academic intent intact.</span></>}
        description="Check and rewrite assessment questions, improve wording, summarize text, ask a question, or consult your uploaded material in a continuing conversation. Everything runs locally."
        actions={
          <>
            <button type="button" className="btn-primary" onClick={() => scrollToId("question-workspace", "teacher-input")}>
              Start with a question →
            </button>
            <button type="button" className="btn-secondary" onClick={() => scrollToId("reference-material")}>
              Add reference material
            </button>
          </>
        }
        trust={["01 Enter a question", "02 Pick a tool", "03 Review & confirm"]}
        clips={TEACHER_CLIPS}
      />

      <details id="reference-material" className="optional-panel glass-card mb-5 rounded-[26px] p-5 sm:p-7" open>
        <summary>
          <div>
            <h2 className="section-title">
              Reference material <span className="optional-tag">Optional</span>
            </h2>
            <p className="section-copy">
              Add course documents first if you want “Summarize text” and “Ask questions” to use them. Not needed for the Bloom tools, so you can collapse this and go straight to your question.
            </p>
          </div>
          <svg className="chevron" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </summary>
        <div className="mt-6 grid gap-5 md:grid-cols-2">
          <div className="grid gap-3 content-start">
            <p className="step-label"><b>A</b>Upload a file</p>
            <FilePicker file={file} onChange={(selected) => { setFile(selected); if (selected) void upload(selected); }} disabled={!!busy} hint="PDF, TXT, MD, CSV, JPG or PNG" />
          </div>
          <div className="grid gap-3 content-start">
            <label htmlFor="teacher-material" className="step-label"><b>B</b>Or paste text</label>
            <textarea
              id="teacher-material"
              className="min-h-32"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Paste lecture notes or a textbook section…"
            />
            <button type="button" className="btn-secondary" disabled={!!busy || !text.trim()} onClick={index}>
              Add pasted text
            </button>
          </div>
        </div>
        {materials.length > 0 && (
          <div className="mt-5">
            <p className="step-label">Added in this session</p>
            <ul className="material-list">
              {materials.map((m) => <li key={m.id}>{m.name}</li>)}
            </ul>
          </div>
        )}
        <button type="button" className="btn-quiet mt-4" disabled={!!busy} onClick={clearNotes}>
          Remove all material
        </button>
      </details>

      <details id="federated-learning" className="optional-panel glass-card mb-5 rounded-[26px] p-5 sm:p-7">
        <summary>
          <div>
            <h2 className="section-title">Federated Bloom training <span className="optional-tag">Separate from Apply Training</span></h2>
            <p className="section-copy">Join a coordinator round using this installation’s confirmed labels. Questions and labels stay here; only the LoRA model update is sent.</p>
          </div>
          <svg className="chevron" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="6 9 12 15 18 9" /></svg>
        </summary>
        <div className="mt-5 grid gap-4">
          <div className="grid gap-3 md:grid-cols-2">
            <label className="grid gap-2"><span className="step-label">Coordinator HTTPS URL</span>
              <input value={flCoordinator} onChange={(event) => setFlCoordinator(event.target.value)} placeholder="https://school-coordinator.example" autoComplete="url" />
            </label>
            <label className="grid gap-2"><span className="step-label">Client display name</span>
              <input value={flDisplayName} onChange={(event) => setFlDisplayName(event.target.value)} placeholder="School or installation name" />
            </label>
          </div>
          <label className="grid gap-2 md:max-w-xl"><span className="step-label">One-time invitation key</span>
            <input type="password" value={flInvitation} onChange={(event) => setFlInvitation(event.target.value)} autoComplete="off" />
          </label>
          <div className="field-row flex-wrap">
            <button type="button" className="btn-secondary" disabled={!!flBusy || !flCoordinator || !flDisplayName || !flInvitation}
              onClick={() => void registerFederatedClient()}>{flBusy === "register" ? "Registering…" : "Register Client"}</button>
            <span className="field-hint">{flClientId ? `This installation: ${flClientId}` : "Not registered on this coordinator"}</span>
          </div>
          {flClientId && (
            <div className="field-row flex-wrap">
              <button type="button" className="btn-primary" disabled={!!flBusy || !flClientId || !flCoordinator}
                onClick={() => void runFederatedLocalTraining()}>{flBusy === "training" ? "Starting local training…" : "Start Federated Training"}</button>
              {flTrainingState === "update_ready" && <button type="button" className="btn-primary" disabled={!!flBusy}
                onClick={() => void submitFederatedUpdate()}>{flBusy === "submit" ? "Submitting…" : "Submit Model Update"}</button>}
              <button type="button" className="btn-secondary" disabled={!!flBusy || !flClientId || !flCoordinator}
                onClick={() => void synchronizeFederatedModel()}>{flBusy === "sync" ? "Synchronizing…" : "Synchronize Global Model"}</button>
              <button type="button" className="btn-quiet" disabled={!!flBusy}
                onClick={() => void pollFederatedClientTraining()}>Check Local Training Status</button>
            </div>
          )}
          <div className="field-row flex-wrap">
            <label className="field-row gap-2"><span className="step-label">Minimum clients for coordinator quorum</span>
              <input type="number" min={2} max={1000} value={flQuorum} onChange={(event) => setFlQuorum(Math.max(2, Number(event.target.value) || 2))} className="w-24" />
            </label>
            <button type="button" className="btn-secondary"
              disabled={!!flBusy || !flLocalCoordinatorStatus?.server_enabled || (flLocalCoordinatorStatus?.registered_clients ?? 0) < flQuorum}
              onClick={() => void startFederatedRound()}>{flBusy === "round" ? "Opening round…" : "Start Federated Round (Coordinator)"}</button>
            <button type="button" className="btn-secondary" disabled={!!flBusy || !flLocalCoordinatorStatus?.round?.quorum_reached || !["collecting", "ready", "timed_out"].includes(flLocalCoordinatorStatus?.round?.status)}
              onClick={() => void aggregateFederatedRound()}>{flBusy === "aggregate" ? "Aggregating and evaluating…" : "Aggregate & Evaluate Round"}</button>
            <button type="button" className="btn-primary" disabled={!!flBusy || flLocalCoordinatorStatus?.round?.status !== "awaiting_approval" || !flLocalCoordinatorStatus?.round?.evaluation?.passed}
              onClick={() => void approveFederatedCandidate()}>{flBusy === "approve" ? "Approving…" : "Approve Global Model"}</button>
            <button type="button" className="btn-quiet" disabled={!!flBusy || flLocalCoordinatorStatus?.round?.status !== "awaiting_approval" || !flLocalCoordinatorStatus?.round?.evaluation?.passed}
              onClick={() => void rejectFederatedCandidate()}>{flBusy === "reject" ? "Rejecting…" : "Reject Candidate"}</button>
            <button type="button" className="btn-quiet" disabled={!!flBusy || !flLocalCoordinatorStatus?.round?.update_count}
              onClick={() => void federatedRequest("/round/rollback").then(() => setFlMessage("Previous approved global model restored.")).catch((error) => setFlMessage(String(error).replace("Error: ", "")))}>Roll Back</button>
            <button type="button" className="btn-quiet" disabled={!!flBusy}
              onClick={() => void refreshFederatedStatus()}>Check Round Status</button>
          </div>
          {flMessage && <p className="field-hint" role="status">{flMessage}</p>}
          {flTrainingState === "running" && <p className="field-hint" role="status">Local CPU training is running. {flMessage}</p>}
          {flStatus && (
            <div className="grid gap-3 rounded-2xl border border-slate-200 bg-white/60 p-4" aria-label="Federated round status">
              <p className="eyebrow">{flClientId ? "Registered coordinator status" : "This coordinator status"}</p>
              <div className="field-row flex-wrap"><strong>Global model v{flStatus.model_version ?? 0}</strong>
                <span>Round {flStatus.round?.round_id ?? 0}: {flStatus.round?.status ?? "idle"}</span>
                <span>Updates {flStatus.round?.update_count ?? 0} / quorum {flStatus.round?.min_clients ?? 2}</span>
              </div>
              <p className="field-hint">Clients: {flStatus.registered_clients ?? 0} registered · {flStatus.connected_clients ?? 0} recently connected · {flStatus.eligible_clients ?? 0} eligible · {flStatus.round?.participants?.length ?? 0} selected</p>
              {(flStatus.clients?.length ?? 0) > 0 && <p className="field-hint">{flStatus.clients.map((client: Record<string, any>) => `${client.display_name} (${client.client_id}): ${client.revoked ? "revoked" : client.connected ? "connected" : "offline"}${client.eligible ? ", eligible" : ""}`).join(" · ")}</p>}
              {flStatus.round?.participating_clients?.length > 0 && <p className="field-hint">Submitted updates: {flStatus.round.participating_clients.join(", ")}</p>}
              {flStatus.round?.evaluation && <details><summary className="step-label">Evaluation results (accuracy, macro-F1, QWK, per-class)</summary><pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap break-words text-xs">{JSON.stringify(flStatus.round.evaluation, null, 2)}</pre></details>}
              <p className="field-hint">{flStatus.privacy_note || "Model updates can reveal information about training data. Federated learning does not guarantee privacy."}</p>
              {!flStatus.server_enabled && <p className="field-hint">Coordinator registration is disabled. Set FL_REGISTRATION_KEY on the coordinator installation.</p>}
            </div>
          )}
          {flClientId && flLocalCoordinatorStatus && <div className="grid gap-2 rounded-2xl border border-slate-200 bg-white/60 p-4">
            <p className="eyebrow">This EduGuard installation’s coordinator</p>
            <p className="field-hint">{flLocalCoordinatorStatus.server_enabled ? `Global model v${flLocalCoordinatorStatus.model_version ?? 0} · round ${flLocalCoordinatorStatus.round?.round_id ?? 0} (${flLocalCoordinatorStatus.round?.status ?? "idle"}) · ${flLocalCoordinatorStatus.registered_clients ?? 0} clients registered.` : "Coordinator actions above are disabled here. Configure FL_REGISTRATION_KEY on the installation that hosts the coordinator."}</p>
          </div>}
        </div>
      </details>

      <section id="question-workspace" className="teacher-console guided glass-card rounded-[26px] p-5 sm:p-7" aria-labelledby="tool-heading">
        <div className="field-row">
          <div>
            <p className="eyebrow">Question workspace</p>
            <h2 id="tool-heading" className="section-title mt-3">What would you like to do?</h2>
          </div>
          <span className={`inline-status ${classifierStatus.cls}`} role="status">
            <i aria-hidden="true" />
            {classifierStatus.text}
          </span>
        </div>

        <div>
          <p className="step-label"><b>1</b>Choose a tool</p>
          <div className="ui-tabs" role="tablist" aria-label="Teacher tools">
            {TOOLS.map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={tool === t.id}
                aria-controls="tool-panel"
                className="ui-tab"
                onClick={() => selectTool(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div id="tool-panel" role="tabpanel" aria-labelledby={`tab-${tool}`} className="tool-panel">
          <p className="tool-intro">{activeTool.intro}</p>

          {tool === "consult" && (
            <div className="mt-4 grid gap-3">
              <label className="step-label" htmlFor="consult-source-mode">Answer sources</label>
              <select id="consult-source-mode" value={consultKnowledgeMode}
                onChange={(e) => setConsultKnowledgeMode(e.target.value as "material_only" | "material_and_general")}>
                <option value="material_only">Uploaded material only</option>
                <option value="material_and_general">Uploaded material plus general knowledge</option>
              </select>
              <p className="field-hint">When general knowledge is enabled, the model labels it separately from information found in your material.</p>
              {consultMessages.length > 0 && (
                <div className="grid gap-3 rounded-2xl border border-slate-200 p-4" aria-label="Consult conversation">
                  {consultMessages.map((message, index) => (
                    <article key={`${index}-${message.role}`} className="rounded-xl bg-white/70 p-3">
                      <p className="eyebrow">{message.role === "user" ? "You" : "EduGuard"}</p>
                      <AnswerContent content={message.content} className="teacher-answer mt-2" />
                      {message.role === "assistant" && message.sources?.length ? (
                        <p className="field-hint mt-2">Sources: {message.sources.map((source) => `${source.source || "Uploaded material"}${source.page ? `, p. ${source.page}` : ""}`).join(" · ")}</p>
                      ) : null}
                    </article>
                  ))}
                  <button type="button" className="btn-quiet justify-self-start" disabled={!!busy} onClick={() => setConsultMessages([])}>Clear conversation</button>
                </div>
              )}
            </div>
          )}

          <div>
            <label htmlFor="teacher-input" className="step-label"><b>2</b>{activeTool.inputLabel}</label>
            <textarea
              id="teacher-input"
              className={tool === "summary" ? "min-h-48" : "min-h-32"}
              value={q}
              onChange={(e) => handleQuestionChange(e.target.value)}
              onKeyDown={onQuestionKeyDown}
              placeholder={activeTool.placeholder}
              aria-describedby="teacher-input-hint"
            />
            <span id="teacher-input-hint" className="field-hint">{activeTool.hint}</span>
          </div>

          {tool === "rewrite" && (
            <fieldset>
              <legend className="step-label"><b>3</b>Target Bloom level</legend>
              <div className="level-grid">
                {BLOOM_LEVELS.map((l) => (
                  <button
                    key={l.level}
                    type="button"
                    className="level-chip"
                    aria-pressed={targetLevel === l.level}
                    onClick={() => handleTargetLevelSelect(l.level)}
                    disabled={!!busy}
                  >
                    <strong>{l.level} <small className="text-[#66819e]">{l.code}</small></strong>
                    <span>{l.hint}</span>
                  </button>
                ))}
              </div>
            </fieldset>
          )}

          <div className="field-row">
            <span className="kbd-hint">
              {waitingForClassifier
                ? "The Bloom classifier loads on this computer when you run this tool."
                : !q.trim()
                  ? `Enter ${tool === "summary" ? "some text" : "a question"} to continue.`
                  : <>Press <kbd>Ctrl</kbd> + <kbd>Enter</kbd> to run</>}
            </span>
            <button type="button" className="btn-primary" disabled={!canRun} onClick={runActiveTool}>
              {primaryLabel} →
            </button>
          </div>
        </div>
      </section>

      <section ref={resultsRef} className="mt-5" aria-live="polite" aria-label="Results">
        {!hasResults ? (
          <div className="results-empty">
            Results appear here. Nothing is sent outside this computer.
          </div>
        ) : (
          <div className="teacher-results">
            {documentBloomResults.length > 0 && (
              <article className="glass-card teacher-result-card rounded-[22px] p-5">
                <p className="eyebrow">Bloom levels from the uploaded question paper</p>
                <div className="mt-4 grid gap-3">
                  {documentBloomResults.map((item, index) => (
                    <section key={`${item.source}-${item.number}-${item.page ?? ""}-${index}`} className="rounded-xl border border-slate-200 bg-white/70 p-4">
                      <div className="field-row">
                        <strong>Question {item.number}{item.part ? `.${item.part}` : ""}</strong>
                        <span className="teacher-level"><strong>{item.level}</strong></span>
                      </div>
                      <p className="teacher-answer mt-2">{item.question}</p>
                      <p className="field-hint mt-2">{item.source}{item.page ? ` · page ${item.page}` : ""}</p>
                    </section>
                  ))}
                </div>
                <p className="field-hint mt-4">Review the extracted question text and predicted levels against the original PDF.</p>
                {documentBloomTruncated && <p className="field-hint mt-2" role="status">This PDF contains more than 100 detected questions. Showing the first 100.</p>}
              </article>
            )}
            {level && (
              <article className="glass-card teacher-result-card rounded-[22px] p-5">
                <p className="eyebrow">Bloom classification</p>
                <div className="teacher-level">
                  <strong>{level}</strong>
                </div>
                <p className="section-copy">
                  Is this right? Confirm it, or choose the correct level. Confirmed levels stay on this
                  computer and help improve the classifier.
                </p>
                <div className="mt-4 flex flex-wrap items-center gap-2">
                  <label htmlFor="confirm-level" className="sr-only">
                    Correct Bloom level
                  </label>
                  <select
                    id="confirm-level"
                    style={{ width: "auto" }}
                    value={confirmLevel || level}
                    onChange={(e) => {
                      setConfirmLevel(e.target.value);
                      setLabelNote("");
                    }}
                  >
                    {BLOOM_LEVELS.map((l) => (
                      <option key={l.level} value={l.level}>
                        {l.level} ({l.code})
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={labelSaving}
                    onClick={() => saveConfirmedLevel(level)}
                  >
                    {labelSaving ? "Saving…" : (confirmLevel && confirmLevel !== level) ? "Save correction" : "Confirm level"}
                  </button>
                </div>
                {labelNote && <p className="field-hint" role="status">{labelNote}</p>}
              </article>
            )}
            {mod && (
              <article className="glass-card teacher-result-card teacher-rewrite-card rounded-[22px] p-5">
                <p className="eyebrow">Higher level rewrite suggestion</p>
                <h2 className="section-title mt-2">Elevate to {mod.target_higher_level}</h2>
                <p className="teacher-reason">{mod.reason}</p>
                <div className="teacher-rewrite">
                  <span>Suggested rewrite</span>
                  <p>{mod.higher_level_rewrite}</p>
                </div>
              </article>
            )}
            {linguisticMod && (
              <article className="glass-card teacher-result-card rounded-[22px] p-5">
                <p className="eyebrow">Improved wording</p>
                <div className="teacher-comparison">
                  <div>
                    <span className="text-sm font-semibold text-[#66819e]">Original</span>
                    <p className="mt-2 text-sm leading-relaxed">{linguisticMod.original}</p>
                  </div>
                  <div className="text-center text-2xl text-[#416ce4]" aria-hidden="true">→</div>
                  <div>
                    <span className="text-sm font-semibold text-[#29795f]">Improved</span>
                    <p className="mt-2 text-sm leading-relaxed">{linguisticMod.improved}</p>
                  </div>
                </div>
                <button type="button" className="btn-quiet mt-3" onClick={() => handleQuestionChange(linguisticMod.improved)}>
                  Use improved version
                </button>
              </article>
            )}
            {targetRewrite?.rewritten && (
              <article className="glass-card teacher-result-card teacher-rewrite-card rounded-[22px] p-5">
                <p className="eyebrow">Target level rewrite</p>
                <h2 className="section-title mt-2">Rewritten for {targetRewrite.target_level}</h2>
                <div className="teacher-rewrite">
                  <span>Original</span>
                  <p className="text-sm text-gray-600">{targetRewrite.original}</p>
                </div>
                <div className="teacher-rewrite">
                  <span>Rewritten</span>
                  <p>{targetRewrite.rewritten}</p>
                </div>
                {targetRewrite.verified_level ? (
                  targetRewrite.verified_level.toLowerCase() === targetRewrite.target_level.toLowerCase() ? (
                    <p className="field-hint">
                      Checked by the Bloom classifier: reads as {targetRewrite.verified_level}
                      {targetRewrite.attempts && targetRewrite.attempts > 1 ? ` (best of ${targetRewrite.attempts} drafts)` : ""}. Still review it before use.
                    </p>
                  ) : (
                    <p className="field-hint" style={{ color: "var(--warn)" }}>
                      The Bloom classifier reads this rewrite as {targetRewrite.verified_level}, not {targetRewrite.target_level}
                      {targetRewrite.attempts && targetRewrite.attempts > 1 ? ` (closest of ${targetRewrite.attempts} drafts)` : ""}. Edit it or try again.
                    </p>
                  )
                ) : (
                  <p className="field-hint">Check the rewrite before use. To verify its level, paste it into “Check Bloom level”.</p>
                )}
              </article>
            )}
            {summary && (
              <article className="glass-card teacher-result-card rounded-[22px] p-5">
                <p className="eyebrow">Local summary</p>
                <p className="teacher-answer">{summary}</p>
              </article>
            )}
            {answer && (
              <article className="glass-card teacher-result-card rounded-[22px] p-5">
                <p className="eyebrow">Answer from the local model</p>
                <AnswerContent content={answer} className="teacher-answer" />
              </article>
            )}
          </div>
        )}
      </section>

      {error && (
        <ErrorModal
          title={errorTitle(error)}
          message={error}
          onClose={() => setError("")}
          action={
            !classifierLoaded && !busy ? (
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setError("");
                  void loadBloomClassifier();
                }}
              >
                Retry loading
              </button>
            ) : undefined
          }
        />
      )}

      {typeof document !== "undefined" && showTrainingModal && createPortal(
        <div className="error-modal-backdrop" onClick={() => setShowTrainingModal(false)}>
          <section className="error-modal glass-card local-training-modal" role="dialog" aria-modal="true"
            aria-labelledby="local-training-title" onClick={(event) => event.stopPropagation()}>
            <span className="error-modal-icon local-training-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 3v3M12 18v3M3 12h3m12 0h3M5.64 5.64l2.12 2.12m8.48 8.48 2.12 2.12m0-12.72-2.12 2.12m-8.48 8.48-2.12 2.12" />
                <circle cx="12" cy="12" r="4" />
              </svg>
            </span>
            <h2 id="local-training-title">
              {trainingOffer ? "Train the Bloom classifier on this PC?" : localTraining?.state === "running" ? "Training the local classifier" : localTraining?.state === "complete" ? "Local training finished" : "Local training needs attention"}
            </h2>
            {trainingOffer && localTraining?.state !== "running" ? (
              <>
                <p>{trainingOffer.label_count} unique questions have confirmed Bloom levels. You reached the {trainingOffer.threshold}-question milestone.</p>
                <p>This job fine-tunes the classifier on this PC’s confirmed questions using the CPU. The questions and course files stay on this PC.</p>
                <p>Estimated time: about {formatDuration(trainingOffer.estimated_seconds)} or longer, depending on this computer. Training needs examples from at least two Bloom levels and promotes the candidate only if it passes a local holdout check.</p>
                <div className="error-modal-actions">
                  <button type="button" className="btn-secondary" disabled={trainingStarting} onClick={() => { setTrainingOffer(null); setShowTrainingModal(false); }}>Not now</button>
                  <button type="button" className="btn-primary" disabled={trainingStarting} onClick={() => void startLocalTraining()}>
                    {trainingStarting ? "Starting…" : "Yes, train locally"}
                  </button>
                </div>
              </>
            ) : localTraining?.state === "running" ? (
              <>
                <p>{localTraining.message || "Training with confirmed questions on the CPU…"}</p>
                <p>Elapsed: {formatDuration(localTraining.elapsed_seconds || 0)} · Estimated remaining: {formatDuration(localTraining.estimated_remaining_seconds || localTraining.estimated_seconds || 0)}</p>
                {localTraining.total ? (
                  <div className="local-training-progress" role="progressbar" aria-valuenow={Math.round(100 * (localTraining.step || 0) / localTraining.total)} aria-valuemin={0} aria-valuemax={100}>
                    <span style={{ width: `${Math.max(0, Math.min(100, Math.round(100 * (localTraining.step || 0) / localTraining.total)))}%` }} />
                  </div>
                ) : <div className="local-training-progress"><span style={{ width: "18%" }} /></div>}
                <p className="text-sm">You can close this window; training will continue in the background.</p>
                <div className="error-modal-actions"><button type="button" className="btn-secondary" onClick={() => setShowTrainingModal(false)}>Close</button></div>
              </>
            ) : localTraining?.state === "complete" ? (
              <>
                <p>{localTraining.result?.message || "Local training is complete."}</p>
                {localTraining.result && <p>Holdout accuracy: {Math.round((localTraining.result.base_accuracy || 0) * 100)}% before, {Math.round((localTraining.result.candidate_accuracy || 0) * 100)}% after.</p>}
                <div className="error-modal-actions"><button type="button" className="btn-primary" onClick={() => setShowTrainingModal(false)}>Done</button></div>
              </>
            ) : (
              <>
                <p>{localTraining?.error || "The local CPU training job could not start."}</p>
                <div className="error-modal-actions">
                  <button type="button" className="btn-secondary" onClick={() => setShowTrainingModal(false)}>Close</button>
                  <button type="button" className="btn-primary" disabled={trainingStarting} onClick={() => void startLocalTraining()}>{trainingStarting ? "Starting…" : "Try again"}</button>
                </div>
              </>
            )}
          </section>
        </div>,
        document.body,
      )}

      {busy && <LoadingComponent label={busy} hint={loadingHint} showGame={true} onCancel={cancelOperation} progress={progress} />}
      {showSuccess && <LoadingComponent label="" hint="Operation completed successfully" success={true} successMessage={success.message} finalElapsed={success.elapsed} />}
    </main>
  );
}

export default TeacherStudio;
