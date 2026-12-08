"""Evaluate exact citations in isolated libraries, without changing a student's data."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from lecturelens.db.connection import get_connection, init_db
from lecturelens.services.document_store import store_pages
from lecturelens.services.lecture_files import extract_material
from lecturelens.services.search import search_passages


def evaluate(sources, cases, ocr_modes):
    if not sources or not cases:
        raise ValueError("Provide at least one source file and one study question.")
    if len({(item["module"], item["path"].name) for item in sources}) != len(sources):
        raise ValueError("Source filenames must be unique within each module.")
    report = {}
    # Build a fresh evaluation library for each OCR mode.
    with TemporaryDirectory(prefix="lecturelens-eval-") as temporary:
        for ocr in ocr_modes:
            with closing(get_connection(Path(temporary) / f"ocr-{ocr}.db")) as conn:
                init_db(conn)
                modules = {}
                documents = {}
                for source in sources:
                    code, path = source["module"], source["path"]
                    if code not in modules:
                        modules[code] = conn.execute(
                            "INSERT INTO modules (code, name) VALUES (?, ?)",
                            (code, code),
                        ).lastrowid
                    titles = {}
                    data = path.read_bytes()
                    unit, pages = extract_material(
                        path.name, data, ocr, slide_titles=titles
                    )
                    doc_id = store_pages(
                        conn,
                        modules[code],
                        path.name,
                        data,
                        pages,
                        slide_titles=titles if unit == "Slide" else None,
                    )
                    documents[code, path.name] = doc_id
                conn.commit()

                # Score citation rank once with a module filter and once across the library.
                for scope in ("module", "all"):
                    results = []
                    for case in cases:
                        code, filename = case["module"], case["file"]
                        expected = int(case["position"])
                        if expected < 1 or (code, filename) not in documents:
                            raise ValueError(
                                f"Invalid citation for {filename}: {expected}."
                            )
                        hits = search_passages(
                            conn,
                            modules[code] if scope == "module" else None,
                            case["question"],
                            limit=5,
                        )
                        rank = next(
                            (
                                i
                                for i, hit in enumerate(hits, 1)
                                if hit["document_id"] == documents[code, filename]
                                and hit["page_number"] == expected
                            ),
                            None,
                        )
                        results.append(
                            {
                                "question": case["question"],
                                "module": code,
                                "file": filename,
                                "position": expected,
                                "rank": rank,
                            }
                        )
                    ranks = [row["rank"] for row in results]
                    report[f"{scope}, OCR {'on' if ocr else 'off'}"] = {
                        "recall1": ranks.count(1) / len(ranks),
                        "recall5": sum(rank is not None for rank in ranks) / len(ranks),
                        "mrr": sum(1 / rank for rank in ranks if rank) / len(ranks),
                        "cases": results,
                    }
    return report


# Format evaluation metrics and optional deltas for local reports and CI.
def markdown(report, baseline=None):
    lines = [
        "| Scope | Questions | Recall@1 | Recall@5 | MRR@5 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, result in report.items():
        previous = (baseline or {}).get(mode)
        if previous:
            old_cases = [
                tuple(row[key] for key in ("question", "module", "file", "position"))
                for row in previous["cases"]
            ]
            new_cases = [
                tuple(row[key] for key in ("question", "module", "file", "position"))
                for row in result["cases"]
            ]
            if old_cases != new_cases:
                raise ValueError(f"The baseline questions differ for {mode}.")
        values = [f"{result[key]:.3f}" for key in ("recall1", "recall5", "mrr")]
        if previous:
            values = [
                f"{previous[key]:.3f} → {value}"
                for key, value in zip(
                    ("recall1", "recall5", "mrr"), values, strict=True
                )
            ]
        lines.append(f"| {mode} | {len(result['cases'])} | {' | '.join(values)} |")
    return "\n".join(lines)


# Load the demo or a supplied evaluation manifest and write the requested report.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument(
        "--cases", type=Path, help="CSV case file instead of cases in the manifest"
    )
    parser.add_argument("--ocr", choices=("off", "on", "both"), default="both")
    parser.add_argument("--baseline", type=Path, help="Previous JSON report")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--demo", action="store_true", help="Run with generated sample notes"
    )
    args = parser.parse_args()
    if args.demo == bool(args.manifest):
        parser.error("Choose exactly one of a manifest or --demo.")

    with TemporaryDirectory(prefix="lecturelens-eval-demo-") as temporary:
        if args.demo:
            root = Path(temporary)
            files = [
                (
                    "DSA",
                    "queues.txt",
                    (
                        "A queue removes the earliest inserted element first. "
                        "Its discipline is first in, first out, also called FIFO."
                    ),
                ),
                (
                    "WEB",
                    "styles.txt",
                    (
                        "CSS controls the visual presentation of HTML. "
                        "A stylesheet sets colors, fonts, layout and spacing."
                    ),
                ),
            ]
            for _, name, content in files:
                (root / name).write_text(content, encoding="utf-8")
            manifest = {
                "sources": [{"module": code, "path": name} for code, name, _ in files],
                "cases": [
                    {
                        "module": "DSA",
                        "file": "queues.txt",
                        "position": 1,
                        "question": "Which collection removes the item that arrived earliest?",
                    },
                    {
                        "module": "WEB",
                        "file": "styles.txt",
                        "position": 1,
                        "question": "What language sets the visual styles of an HTML page?",
                    },
                ],
            }
        else:
            root = args.manifest.resolve().parent
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

        try:
            if args.cases:
                with args.cases.open(encoding="utf-8", newline="") as file:
                    manifest["cases"] = list(csv.DictReader(file))
            sources = [
                {"module": item["module"], "path": root / item["path"]}
                for item in manifest["sources"]
            ]
            modes = (False, True) if args.ocr == "both" else (args.ocr == "on",)
            report = evaluate(sources, manifest["cases"], modes)
            previous = (
                json.loads(args.baseline.read_text(encoding="utf-8"))
                if args.baseline
                else None
            )
            print(markdown(report, previous))
        except (KeyError, ValueError, OSError) as exc:
            parser.error(str(exc))
        if args.json_out:
            args.json_out.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        if args.demo and any(item["recall5"] < 1 for item in report.values()):
            parser.exit(1, "The demo must find both expected citations.\n")


if __name__ == "__main__":
    main()
