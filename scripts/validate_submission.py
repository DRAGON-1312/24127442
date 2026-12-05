"""Validate saved submission evidence; never import analysis code or run experiments.

Run from any directory: python -B scripts/validate_submission.py [--html]
Uses the standard library only, including in the Pages build environment.
"""
import argparse
import csv
import hashlib
import json
import re
import runpy
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "01_EDA_tabular", "02_preprocessing_tabular",
    "03_EDA_text", "04_preprocessing_text",
)


def require(condition, message):
    if not condition:
        raise SystemExit("FAIL: " + message)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.images = 0

    def handle_starttag(self, tag, attrs):
        self.images += tag == "img"
        self.targets.extend(value for key, value in attrs if key in {"href", "src"} and value)


def validate(html=False):
    config = runpy.run_path(str(ROOT / "src/config.py"))
    require(config.get("FAST") is False, "config FAST must be False")
    required = config["REQUIRED_RESULTS"]
    require(len(required) == len(set(required)), "duplicate required-result paths")
    text = config.get("TEXT_RESULTS", [])
    require(len(text) == 30, "exactly 30 Text results must be registered")
    require(set(text) == {p.relative_to(ROOT).as_posix() for p in (ROOT / "results").glob("text_*.csv")},
            "Text registry must match all saved Text CSVs")
    for name in required:
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts
                and path.parts[0] == "results" and path.suffix == ".csv", f"invalid result path: {name}")
        path = ROOT / path
        require(path.is_file() and path.stat().st_size > 0, f"missing/empty result: {name}")
        with path.open(encoding="utf-8", newline="") as handle:
            require(bool(next(csv.reader(handle), [])), f"missing CSV header: {name}")
    print(f"PASS: {len(required)} required CSVs, including all 30 Text results")

    inventory = json.loads((ROOT / "docs/submission_evidence.json").read_text(encoding="utf-8"))
    for name, expected in inventory["sha256_lf"].items():
        path = ROOT / name
        require(path.is_file(), f"accepted artifact missing: {name}")
        actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if name in inventory.get("notebook_execution_sha256", {}):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "markdown":
                    cell["source"] = []
            execution = hashlib.sha256(json.dumps(
                notebook, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            require(execution == inventory["notebook_execution_sha256"][name],
                    f"notebook code, outputs, counts or metadata changed: {name}")
            presentation = inventory.get("notebook_presentation_sha256_lf", {}).get(name)
            require(actual in {expected, presentation}, f"unrecorded notebook presentation change: {name}")
        else:
            require(actual == expected, f"accepted scientific artifact changed: {name}")
    print(f"PASS: {len(inventory['sha256_lf'])} reference artifacts protected; "
          "scientific files and notebook execution content unchanged")
    for name, expected in inventory.get("build_presentation", {}).get("sha256_lf", {}).items():
        path = ROOT / name
        require(path.is_file(), f"presentation source missing: {name}")
        require(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected,
                f"unrecorded build-presentation change: {name}")

    paths = sorted((ROOT / "book").glob("*.ipynb"))
    require({p.stem for p in paths} == set(NOTEBOOKS), "expected exactly four notebooks")
    for path in paths:
        nb = json.loads(path.read_text(encoding="utf-8"))
        require(nb.get("nbformat") == 4, f"invalid notebook: {path.name}")
        require(nb["cells"] and nb["cells"][0]["cell_type"] == "code", f"first cell: {path.name}")
        cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
        first = "".join("".join(o.get("text", [])) for o in cells[0].get("outputs", [])
                        if o.get("output_type") == "stream")
        require("FAST=False" in first.splitlines() and "FAST=True" not in first, f"full-mode output: {path.name}")
        require([c.get("execution_count") for c in cells] == list(range(1, len(cells) + 1)),
                f"non-sequential execution: {path.name}")
        require(all(not any(o.get("output_type") == "error" for o in c.get("outputs", []))
                    for c in nb["cells"]), f"error output: {path.name}")
        require(all(c.get("metadata", {}).get("execution", {}).get("shell.execute_reply")
                    for c in cells), f"missing saved execution timestamps: {path.name}")
        print(f"PASS: {path.name}: {len(cells)} sequential, timestamped full-mode cells; no errors")

    toc = (ROOT / "book/_toc.yml").read_text(encoding="utf-8")
    chapters = re.findall(r"^\s*-\s*file:\s*([^\s#]+)", toc, re.MULTILINE)
    require(chapters == [*NOTEBOOKS, "report"], "chapter order/report TOC entry")
    report = (ROOT / "book/report.md").read_text(encoding="utf-8")
    require(len(report.split()) > 500 and "## References" in report, "report content/references missing")
    for name in ["README.md", "book/index.md", "book/report.md"]:
        content = (ROOT / name).read_text(encoding="utf-8")
        require(not re.search(r"(?:[A-Z]:[\\/](?:Users|HCMUS)|/Users/|/home/)", content),
                f"personal absolute path in submission prose: {name}")
        require("not completed yet" not in content, f"stale completion text: {name}")
    book_config = (ROOT / "book/_config.yml").read_text(encoding="utf-8")
    require("execute_notebooks: 'off'" in book_config and "thebe: false" in book_config,
            "static publication settings")
    print("PASS: report, navigation and static publication settings")

    if html:
        folder = ROOT / "book/_build/html"
        pages = [folder / (name + ".html") for name in ("index", *NOTEBOOKS, "report")]
        figures = 0
        for page in pages:
            require(page.is_file(), f"missing rendered page: {page.name}")
            source = page.read_text(encoding="utf-8")
            require("THEBE_JS_URL" not in source and "sphinx-thebe.js" not in source
                    and "text/x-thebe-config" not in source, f"unused Thebe script: {page.name}")
            parser = Links()
            parser.feed(source)
            figures += parser.images
            for target in parser.targets:
                parsed = urlsplit(target)
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                require(not parsed.path.startswith("/"), f"project-site root-relative link: {target}")
                resolved = page.parent / unquote(parsed.path)
                require(resolved.exists(), f"missing local HTML target in {page.name}: {target}")
            require("report.html" in source, f"report absent from navigation: {page.name}")
            if page.stem == "02_preprocessing_tabular" and inventory.get("build_presentation"):
                expected_cells = inventory["build_presentation"]["folded_diagnostic_cells"]
                for index in expected_cells:
                    require(f'id="tabular-diagnostic-{index}"' in source,
                            f"missing folded diagnostic cell: {index}")
                require(source.count('<details class="admonition hide below-input">') == len(expected_cells)
                        and source.count("Show detailed diagnostic output") == len(expected_cells),
                        f"expected {len(expected_cells)} native, expandable diagnostic outputs")
        require(figures > 0, "no rendered notebook figures")
        print(f"PASS: all {len(pages)} book pages, {figures} image elements, local links/assets; no Thebe scripts")
        if inventory.get("build_presentation"):
            print(f"PASS: {len(inventory['build_presentation']['folded_diagnostic_cells'])} Tabular outputs "
                  "use native expandable details; notebooks unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", action="store_true", help="also validate the completed HTML build")
    validate(parser.parse_args().html)
