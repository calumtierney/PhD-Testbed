"""Build the Part B submission files from a Word export of the editable draft.

    python docs/paper/make_submission_docx.py <export.json | export.docx> [--out docs/paper]

The input is the document app's docx export: either the .docx itself, or the
JSON its export tool returns (base64 in `data.bytes_b64`). Writes:

  tierney_maropoulos_partb_manuscript.docx  title, abstract, keywords, body, end
      matter and references; no author names (the title page carries them)
  tierney_maropoulos_partb_title_page.docx  title, authors, affiliations,
      corresponding author, counts, declarations (Sage: not sent to reviewers)

What it changes in the export, and why:
  * display equations arrive as LaTeX code blocks; each is converted to a native
    Word equation with pandoc (needs pandoc on the PATH);
  * the document app's own header (the doc title, the date and @-mention line,
    the "Target:" note) and each chart's provenance caption are removed, since
    the figure captions in the text already say what each figure shows;
  * the paper's title becomes the document's Title style.

It prints the counts the submission system asks for: words in the main text
(sections 1-10, with and without tables and captions), figures and tables.
"""
import argparse
import base64
import html
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

AUTHORS = "Calum Tierney and Paul Maropoulos"
AFFILIATION = "School of Mechanical and Aerospace Engineering, Queen's University Belfast, UK"
PARA = re.compile(r"<w:p>(?:(?!</w:p>).)*?</w:p>|<w:p [^>]*>(?:(?!</w:p>).)*?</w:p>", re.S)
MATH_NS = ' xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def text(xml):
    return html.unescape("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml)))


def style(xml):
    m = re.search(r'w:pStyle w:val="([^"]+)"', xml)
    return m.group(1) if m else None


def latex_to_omml(latex, workdir):
    """One display equation as Word's math markup, by way of pandoc."""
    md, out = os.path.join(workdir, "eq.md"), os.path.join(workdir, "eq.docx")
    with open(md, "w") as f:
        f.write("$$" + latex + "$$\n")
    subprocess.run(["pandoc", md, "-o", out], check=True)
    xml = zipfile.ZipFile(out).read("word/document.xml").decode()
    m = re.search(r"<m:oMathPara>.*?</m:oMathPara>", xml, re.S)
    if not m:
        raise RuntimeError(f"pandoc gave no equation for {latex!r}")
    return m.group(0)


def load_export(path):
    if path.endswith(".json") or path.endswith(".txt"):
        data = json.load(open(path))["data"]
        raw = base64.b64decode(data["bytes_b64"])
        assert len(raw) == data["bytes"], "export truncated"
        return raw
    return open(path, "rb").read()


def build_manuscript(raw, workdir, keep_authors=False):
    zin = zipfile.ZipFile(io.BytesIO(raw))
    doc = zin.read("word/document.xml").decode()
    state = {"doc_title_gone": False, "equations": 0}

    def edit(mo):
        p = mo.group(0)
        t, st = text(p), style(p)
        if "bongo_lang_latex_" in p:
            state["equations"] += 1
            return '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>' + latex_to_omml(t, workdir) + "</w:p>"
        if st == "Heading1" and not state["doc_title_gone"]:
            state["doc_title_gone"] = True  # the document app's own title, above the paper's
            return ""
        if "@Calum" in t or t.startswith("Target: Proceedings of the IMechE"):
            return ""
        if re.match(r"^Figure \d+[ .]", t) and " · " in t:
            return ""  # a chart's provenance caption ("Figure 2 · file · extent"); the text's own caption follows it
        if not keep_authors and (t == AUTHORS or t == AFFILIATION or t.startswith("Corresponding author:")):
            return ""
        if st == "Heading2" and t.startswith("A measurement digital twin for risk-directed"):
            return p.replace('w:pStyle w:val="Heading2"', 'w:pStyle w:val="Title"', 1)
        return p

    new = PARA.sub(edit, doc)
    root = re.search(r"<w:document[^>]*>", new).group(0)
    if "xmlns:m=" not in root:
        new = new.replace(root, root[:-1] + MATH_NS + ">", 1)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            zout.writestr(item, new.encode() if item.filename == "word/document.xml" else zin.read(item.filename))
    return out.getvalue(), new, state["equations"]


def counts(document_xml):
    """Words in sections 1-10 (main text), with and without tables and captions;
    figures and tables in the whole manuscript (the notation appendix's table apart)."""
    body = document_xml[document_xml.find("<w:body>"):]
    blocks = re.findall(r"<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>", body, re.S)
    section, text_words, table_words, caption_words = None, 0, 0, 0
    for b in blocks:
        t = text(b)
        st = style(b)
        if b.startswith("<w:tbl>"):
            if section:
                table_words += len(t.split())
            continue
        if st in ("Heading1", "Heading2", "Title"):
            section = t if re.match(r"^\d+ ", t) else None
            continue
        if not section or st == "Heading3":
            continue
        n = len(t.split())
        if re.match(r"^(Table \d+\.|Figure \d+\.)", t):
            caption_words += n
        else:
            text_words += n
    figures = len(set(re.findall(r"Figure (\d+)\. ", text(body))))
    tables = len(set(re.findall(r"Table (\d+)\. ", text(body))))
    return text_words, text_words + table_words + caption_words, figures, tables


def build_title_page(path, workdir, words, words_all, figures, tables):
    md = f"""---
title: "A measurement digital twin for risk-directed, collaborative inspection planning in large-volume aerospace metrology"
---

**Authors**

Calum Tierney^1^ and Paul Maropoulos^1^

^1^ {AFFILIATION}

**Corresponding author**

Calum Tierney, {AFFILIATION}. Email: [placeholder]

**ORCID iDs**

Calum Tierney: [placeholder]. Paul Maropoulos: [placeholder].

**Article type**

Original Research Article, for the special issue "Digital Twin and Edge Integration for Industrial Process Optimization" (topic: Human-Machine Collaborative Twins for Intelligent Manufacturing Decision-Making).

**Counts**

Main text (sections 1 to 10): {words} words, or {words_all} including tables and captions. Figures: {figures}. Tables: {tables}, plus a notation table in Appendix 1.

**Keywords**

Digital twin, large-volume metrology, laser tracker, measurement planning, conformity assessment, decision risk, human-machine collaboration

**Declaration of conflicting interest**

The author(s) declared no potential conflicts of interest with respect to the research, authorship, and/or publication of this article. [To be confirmed by the authors.]

**Funding**

[Placeholder: funder name and grant or award number.]
"""
    src = os.path.join(workdir, "title_page.md")
    with open(src, "w") as f:
        f.write(md)
    subprocess.run(["pandoc", src, "-o", path], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", help="the document app's docx export, or the JSON its export tool returned")
    parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()
    raw = load_export(args.export)
    with tempfile.TemporaryDirectory() as workdir:
        manuscript, xml, n_eq = build_manuscript(raw, workdir)
        words, words_all, figures, tables = counts(xml)
        m_path = os.path.join(args.out, "tierney_maropoulos_partb_manuscript.docx")
        with open(m_path, "wb") as f:
            f.write(manuscript)
        t_path = os.path.join(args.out, "tierney_maropoulos_partb_title_page.docx")
        build_title_page(t_path, workdir, words, words_all, figures, tables)
    left = xml.count("bongo_lang_latex_")
    print(f"{m_path}: {n_eq} equations converted ({left} left as LaTeX); "
          f"main text {words} words ({words_all} with tables and captions); {figures} figures, {tables} tables")
    print(f"{t_path}")
    if left:
        sys.exit(1)


if __name__ == "__main__":
    main()
