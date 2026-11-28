"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import PasswordInput from "./password-input";
import { clearSession, saveSession, useSession } from "./session";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
type Mode = "setup" | "recover" | "change" | "complete";

function formatApiError(detail: unknown, fallback: string): string {
	if (typeof detail === "string" && detail.trim()) return detail;
	if (Array.isArray(detail)) {
		const fieldNames: Record<string, string> = {
			student_code: "Student access code",
			teacher_code: "Teacher access code",
			new_code: "New access code",
			recovery_key: "Recovery key",
			role: "Workspace",
		};
		const messages = detail.map((issue) => {
			if (typeof issue === "string") return issue;
			if (!issue || typeof issue !== "object") return "";
			const error = issue as { loc?: unknown[]; msg?: unknown };
			const field = Array.isArray(error.loc) ? String(error.loc[error.loc.length - 1] || "") : "";
			const label = fieldNames[field];
			const message = typeof error.msg === "string" ? error.msg : "is invalid";
			return label ? `${label}: ${message}` : message;
		}).filter(Boolean);
		if (messages.length) return messages.join(" ");
	}
	if (detail && typeof detail === "object" && "msg" in detail && typeof detail.msg === "string") {
		return detail.msg;
	}
	return fallback;
}

function RecoveryKey({ value }: { value: string }) {
	const [message, setMessage] = useState("");
	function download() {
		const blob = new Blob([`EduGuard offline recovery key\n\n${value}\n\nKeep this key somewhere safe. Anyone with it can reset either local access code.`], { type: "text/plain" });
		const url = URL.createObjectURL(blob);
		const anchor = document.createElement("a");
		anchor.href = url;
		anchor.download = "eduguard-recovery-key.txt";
		anchor.click();
		URL.revokeObjectURL(url);
		setMessage("Recovery key file downloaded.");
	}
	async function copy() {
		try {
			await navigator.clipboard.writeText(value);
			setMessage("Recovery key copied.");
		} catch {
			setMessage("Copy was unavailable. Select and copy the key above.");
		}
	}
	return (
		<div className="mt-5 grid gap-3 rounded-2xl border border-amber-300/60 bg-amber-50/70 p-4">
			<strong>Save this recovery key now</strong>
			<code className="break-all rounded-xl bg-white/80 p-3 text-sm">{value}</code>
			<div className="flex flex-wrap gap-2">
				<button type="button" className="btn-secondary" onClick={() => void copy()}>Copy key</button>
				<button type="button" className="btn-secondary" onClick={download}>Download key</button>
			</div>
			<p className="text-sm">It works offline and can reset either access code. A reset creates a new recovery key, so replace your saved copy.</p>
			{message && <p role="status" className="text-sm">{message}</p>}
		</div>
	);
}

export default function AccountAccess() {
	const session = useSession();
	const [configured, setConfigured] = useState<boolean | null>(null);
	const [mode, setMode] = useState<Mode>("setup");
	const [role, setRole] = useState<"student" | "teacher">("student");
	const [studentCode, setStudentCode] = useState("");
	const [confirmStudentCode, setConfirmStudentCode] = useState("");
	const [teacherCode, setTeacherCode] = useState("");
	const [confirmTeacherCode, setConfirmTeacherCode] = useState("");
	const [recoveryKey, setRecoveryKey] = useState("");
	const [newCode, setNewCode] = useState("");
	const [confirmCode, setConfirmCode] = useState("");
	const [oneTimeKey, setOneTimeKey] = useState("");
	const [completedRole, setCompletedRole] = useState<"student" | "teacher" | null>(null);
	const [error, setError] = useState("");
	const [busy, setBusy] = useState(false);

	useEffect(() => {
		let live = true;
		fetch(`${API}/auth/setup/status`)
			.then(async (response) => {
				const body = await response.json();
				if (!response.ok) throw new Error(body.detail || "Could not read local access setup.");
				if (live) {
					setConfigured(!!body.configured);
					setMode(body.configured ? "recover" : "setup");
				}
			})
			.catch((reason) => { if (live) setError(String(reason).replace("Error: ", "")); });
		return () => { live = false; };
	}, []);

	async function submit(event: FormEvent) {
		event.preventDefault();
		setError("");
		if (mode === "setup" && (!studentCode.trim() || !teacherCode.trim())) {
			setError("Enter both access codes.");
			return;
		}
		if (mode === "setup" && (studentCode.trim().length < 10 || teacherCode.trim().length < 10)) {
			setError("Each access code must contain at least 10 non-space characters.");
			return;
		}
		if (mode === "setup" && (studentCode.length > 128 || teacherCode.length > 128)) {
			setError("Access codes must be 128 characters or fewer.");
			return;
		}
		if (mode === "setup" && (studentCode !== confirmStudentCode || teacherCode !== confirmTeacherCode)) {
			setError("The access code entries do not match their confirmations.");
			return;
		}
		if ((mode === "change" || mode === "recover") && newCode.trim().length < 10) {
			setError("The new access code must contain at least 10 non-space characters.");
			return;
		}
		if ((mode === "change" || mode === "recover") && newCode.length > 128) {
			setError("The new access code must be 128 characters or fewer.");
			return;
		}
		if (mode === "recover" && recoveryKey.trim().length < 20) {
			setError("Enter the recovery key saved during setup.");
			return;
		}
		if ((mode === "change" || mode === "recover") && newCode !== confirmCode) {
			setError("The new access code entries do not match.");
			return;
		}
		setBusy(true);
		try {
			let path = "";
			let body: Record<string, string> = {};
			if (mode === "setup") {
				if (studentCode.trim() === teacherCode.trim()) throw new Error("Choose different student and teacher access codes.");
				path = "/auth/setup";
				body = { student_code: studentCode, teacher_code: teacherCode };
			} else if (mode === "recover") {
				path = "/auth/recover-code";
				body = { role, recovery_key: recoveryKey, new_code: newCode };
			} else {
				if (!session) throw new Error("Sign in to change this access code, or use your recovery key.");
				path = "/auth/change-code";
				body = { new_code: newCode };
			}
			const response = await fetch(`${API}${path}`, {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
					...(mode === "change" && session ? { Authorization: `Bearer ${session.token}` } : {}),
				},
				body: JSON.stringify(body),
			});
			const result = await response.json();
			if (!response.ok) throw new Error(formatApiError(result.detail, "Could not update the local access code."));
			if (mode === "setup" || mode === "recover") setOneTimeKey(result.recovery_key);
			if (mode === "recover") {
				setCompletedRole(role);
				clearSession();
			}
			if (mode === "change" && result.access_token && session) saveSession({ token: result.access_token, role: session.role });
			setConfigured(true);
			setMode("complete");
		} catch (reason) {
			setError(reason instanceof Error ? reason.message : formatApiError(reason, "Could not update the local access code."));
		} finally {
			setBusy(false);
		}
	}

	if (configured === null && !error) return <main className="page-wrap"><p className="section-copy">Checking this computer’s offline access setup…</p></main>;
	const title = mode === "setup" ? "Set up this computer" : mode === "recover" ? "Recover an access code" : mode === "change" ? "Change your access code" : "Access code updated";
	return (
		<main className="page-wrap fade-in">
			<section className="glass-card mx-auto max-w-xl rounded-[26px] p-6 sm:p-8">
				<p className="eyebrow">Local account access</p>
				<h1 className="display mt-3 text-3xl font-extrabold">{title}</h1>
				{mode === "setup" && <p className="section-copy mt-3">Create separate student and teacher codes for this PC. Codes are stored as salted hashes. Setup works without internet.</p>}
				{mode === "recover" && <p className="section-copy mt-3">Use the recovery key saved during setup to reset either code. This works offline and replaces the recovery key.</p>}
				{mode === "change" && <p className="section-copy mt-3">Changing the code signs out other sessions on this computer.</p>}
				{mode === "complete" && oneTimeKey && <RecoveryKey value={oneTimeKey} />}
				{mode === "complete" && !oneTimeKey && <p role="status" className="section-copy mt-4">Your access code was changed. Other sessions have been signed out.</p>}
				{mode === "complete" ? (
					<div className="mt-6 flex flex-wrap gap-3">
						<Link className="btn-primary" href={(completedRole || session?.role) === "teacher" ? "/teacher" : "/student"}>Continue to workspace →</Link>
						<Link className="btn-secondary" href="/">Home</Link>
					</div>
				) : (
					<form className="mt-6 grid gap-4" onSubmit={submit}>
						{mode === "setup" && <>
							<label>Student access code<PasswordInput value={studentCode} onChange={setStudentCode} placeholder="At least 10 characters" /></label>
							<label>Confirm student access code<PasswordInput value={confirmStudentCode} onChange={setConfirmStudentCode} /></label>
							<label>Teacher access code<PasswordInput value={teacherCode} onChange={setTeacherCode} placeholder="Use a different code" /></label>
							<label>Confirm teacher access code<PasswordInput value={confirmTeacherCode} onChange={setConfirmTeacherCode} /></label>
						</>}
						{mode === "recover" && <>
							<label>Code to reset<select value={role} onChange={(event) => setRole(event.target.value as "student" | "teacher")}><option value="student">Student</option><option value="teacher">Teacher</option></select></label>
							<label>Recovery key<input value={recoveryKey} onChange={(event) => setRecoveryKey(event.target.value)} autoComplete="off" required /></label>
						</>}
						{(mode === "recover" || mode === "change") && <>
							<label>New access code<PasswordInput value={newCode} onChange={setNewCode} placeholder="At least 10 characters" /></label>
							<label>Confirm new access code<PasswordInput value={confirmCode} onChange={setConfirmCode} /></label>
						</>}
						<button className="btn-primary" disabled={busy}>{busy ? "Saving locally…" : mode === "setup" ? "Save local access codes →" : mode === "recover" ? "Reset access code →" : "Change access code →"}</button>
					</form>
				)}
				{error && <p role="alert" className="mt-4 rounded-xl bg-red-50/70 p-3 text-sm text-[#9f3e48]">{error}</p>}
				{configured && mode !== "complete" && <div className="mt-5 flex flex-wrap gap-4 text-sm">
					{session && mode !== "change" && <button type="button" className="text-[#355cda] underline" onClick={() => { setError(""); setMode("change"); }}>Change code while signed in</button>}
					{session && mode !== "recover" && <button type="button" className="text-[#355cda] underline" onClick={() => { setError(""); setMode("recover"); }}>Forgot code? Use recovery key</button>}
					{!session && mode !== "recover" && <button type="button" className="text-[#355cda] underline" onClick={() => { setError(""); setMode("recover"); }}>Forgot code? Use recovery key</button>}
				</div>}
				<p className="mt-6 text-sm text-slate-500"><Link href="/" className="underline">Return home</Link></p>
			</section>
		</main>
	);
}
