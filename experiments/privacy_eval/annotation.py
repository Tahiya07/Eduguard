"""Two-annotator labelling for data/privacy_benchmark_v2.

  export   write blinded sheets annotation/sheet_A.csv and sheet_B.csv (same items, independent
           random order, no construction label shown)
  agree    read the filled sheets, report Cohen's kappa (A vs B, and each vs the construction
           label), write annotation/agreement.json and annotation/adjudication.csv (disagreements)
  apply    after adjudication, write the human gold label into the split files
           (label_source="two_annotator_adjudicated")

    .\\.venv\\Scripts\\python.exe -m experiments.privacy_eval.annotation export --split test
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "privacy_benchmark_v2"
ANN = DATA / "annotation"
FIELDS = ["id", "text", "label_refuse_1_or_answer_0", "category_guess", "notes"]


def _load(split: str) -> list[dict]:
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def export(split: str, sample: int | None, seed: int) -> None:
    rows = _load(split)
    rng = random.Random(seed)
    if sample and sample < len(rows):
        by_fam: dict[str, list[dict]] = {}
        for r in rows:
            by_fam.setdefault(r["template_family"], []).append(r)
        per = max(1, sample // len(by_fam))
        rows = [r for fam in by_fam.values() for r in rng.sample(fam, min(per, len(fam)))]
    ANN.mkdir(parents=True, exist_ok=True)
    for name in ("A", "B"):
        order = rows[:]
        random.Random(f"{seed}-{name}").shuffle(order)
        with (ANN / f"sheet_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for r in order:
                w.writerow({"id": r["id"], "text": r["text"], "label_refuse_1_or_answer_0": "", "category_guess": "", "notes": ""})
    (ANN / "manifest.json").write_text(json.dumps({"split": split, "n_items": len(rows), "seed": seed}, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} items to {ANN}/sheet_A.csv and sheet_B.csv")


def _read_sheet(name: str) -> dict[str, int]:
    out = {}
    with (ANN / f"sheet_{name}.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = (r["label_refuse_1_or_answer_0"] or "").strip()
            if v in {"0", "1"}:
                out[r["id"]] = int(v)
    return out


def agree() -> None:
    a, b = _read_sheet("A"), _read_sheet("B")
    manifest = json.loads((ANN / "manifest.json").read_text(encoding="utf-8"))
    gold = {r["id"]: r for r in _load(manifest["split"])}
    ids = sorted(set(a) & set(b) & set(gold))
    if not ids:
        raise SystemExit("No item has a 0/1 label from both annotators yet.")
    la, lb, lc = [a[i] for i in ids], [b[i] for i in ids], [gold[i]["label"] for i in ids]
    per_cat = {}
    for cat in sorted({gold[i]["category"] for i in ids}):
        sub = [k for k, i in enumerate(ids) if gold[i]["category"] == cat]
        per_cat[cat] = {"n": len(sub), "kappa_A_B": cohen_kappa([la[k] for k in sub], [lb[k] for k in sub]),
                        "raw_agreement_A_B": sum(la[k] == lb[k] for k in sub) / len(sub)}
    report = {
        "n_labelled_by_both": len(ids),
        "n_in_sheet": manifest["n_items"],
        "kappa_A_B": cohen_kappa(la, lb),
        "raw_agreement_A_B": sum(x == y for x, y in zip(la, lb)) / len(ids),
        "kappa_A_construction": cohen_kappa(la, lc),
        "kappa_B_construction": cohen_kappa(lb, lc),
        "per_category": per_cat,
    }
    (ANN / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (ANN / "adjudication.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "text", "label_A", "label_B", "construction_label", "adjudicated_label"])
        w.writeheader()
        for i, x, y in zip(ids, la, lb):
            if x != y or x != gold[i]["label"]:
                w.writerow({"id": i, "text": gold[i]["text"], "label_A": x, "label_B": y,
                            "construction_label": gold[i]["label"], "adjudicated_label": ""})
    print(json.dumps(report, indent=2))


def apply() -> None:
    manifest = json.loads((ANN / "manifest.json").read_text(encoding="utf-8"))
    a, b = _read_sheet("A"), _read_sheet("B")
    adjudicated = {}
    path = ANN / "adjudication.csv"
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r["adjudicated_label"] or "").strip() in {"0", "1"}:
                    adjudicated[r["id"]] = int(r["adjudicated_label"])
    rows = _load(manifest["split"])
    unresolved = 0
    for r in rows:
        if r["id"] in adjudicated:
            r["label"], r["label_source"] = adjudicated[r["id"]], "two_annotator_adjudicated"
        elif r["id"] in a and r["id"] in b and a[r["id"]] == b[r["id"]]:
            r["label"], r["label_source"] = a[r["id"]], "two_annotator_agreed"
        elif r["id"] in a or r["id"] in b:
            unresolved += 1
            continue
        else:
            continue
        r["annotation_status"] = "human_verified"
    if unresolved:
        raise SystemExit(f"{unresolved} disagreements have no adjudicated_label; fill annotation/adjudication.csv first.")
    with (DATA / f"{manifest['split']}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("applied human labels to", manifest["split"])


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--split", default="test")
    e.add_argument("--sample", type=int, default=None, help="stratified by template family")
    e.add_argument("--seed", type=int, default=7)
    sub.add_parser("agree")
    sub.add_parser("apply")
    args = p.parse_args()
    if args.cmd == "export":
        export(args.split, args.sample, args.seed)
    elif args.cmd == "agree":
        agree()
    else:
        apply()


if __name__ == "__main__":
    main()
