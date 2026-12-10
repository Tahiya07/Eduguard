"use client";

export default function AnswerContent({ content, className }: { content: string; className?: string }) {
	const rows: string[][] = [];
	for (const line of content.split(/\r?\n/)) {
		if (!/^\s*\|.*\|\s*$/.test(line)) continue;
		const cells = line.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());
		if (cells.every((cell) => /^:?-{3,}:?$/.test(cell))) continue;
		rows.push(cells);
	}
	if (rows.length < 2) return <p className={className}>{content}</p>;
	return (
		<div className="answer-table-wrap">
			<table className="answer-table">
				<thead><tr>{rows[0].map((cell, i) => <th key={i}>{cell}</th>)}</tr></thead>
				<tbody>{rows.slice(1).map((row, i) => <tr key={i}>{rows[0].map((_, j) => <td key={j}>{row[j] ?? ""}</td>)}</tr>)}</tbody>
			</table>
		</div>
	);
}
