"""Portable reports containing only the case names, expectations and observed answers."""
from html import escape
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET


def _detail(row):
    if "error" in row:
        return row["error"]
    return "\n".join(f"{side}: expected {row['expected'][side]!r}, observed {row['observed'][side]!r}"
                     for side in ("full", "reduced"))


def _xml(text):
    return re.sub(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "\ufffd", text)


def junit(report):
    totals = report["counts"]
    group = ET.Element("testsuite", name="kv-bisect", tests=str(len(report["cases"])),
                       failures=str(totals["failed"]), errors=str(totals["error"]))
    for row in report["cases"]:
        case = ET.SubElement(group, "testcase", classname="kv_bisect.rag", name=_xml(row["name"]), time=str(row["seconds"]))
        status = row["status"]
        if status != "passed":
            child = ET.SubElement(case, "failure" if status == "failed" else "error", message=status)
            child.text = _xml(_detail(row))
    return ET.tostring(group, encoding="unicode", xml_declaration=True)


def html(report):
    rows = "".join("<tr><th>" + escape(r["name"]) + "</th><td>" + r["status"] + "</td><td>" +
                   str(r["calls"]) + "</td><td><pre>" + escape(_detail(r)) + "</pre></td></tr>" for r in report["cases"])
    counts = report["counts"]
    return ("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG regression results</title><style>body{font:16px system-ui;margin:2rem auto;max-width:74rem;padding:0 1rem;color:#15251f}
table{width:100%;border-collapse:collapse}td,th{text-align:left;vertical-align:top;padding:.7rem;border-bottom:1px solid #ccc}
pre{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>RAG regression results</h1>"""
            + f"<p>{counts['passed']} passed · {counts['failed']} failed · {counts['error']} errors · {report['calls']} model calls</p>"
            + "<table><thead><tr><th>Case</th><th>Result</th><th>Calls</th><th>Answers</th></tr></thead><tbody>"
            + rows + "</tbody></table></html>")


def write_report(path, contents):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(contents + "\n")
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
