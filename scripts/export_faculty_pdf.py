"""
Export ModelA_vs_SecureDSCV2_Faculty_Report.md -> ModelA_vs_SecureDSCV2_Faculty_Report.pdf
Uses python-markdown + PyMuPDF (pymupdf.Story) with clean academic styling
and non-splitting figure containers.
"""

import os
import re
import markdown
import pymupdf

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(ROOT_DIR, "ModelA_vs_SecureDSCV2_Faculty_Report.md")
PDF_PATH = os.path.join(ROOT_DIR, "ModelA_vs_SecureDSCV2_Faculty_Report.pdf")

CSS = """
@page {
    size: A4;
    margin: 10mm 13mm 10mm 13mm;
}
body {
    font-family: "Helvetica", "Arial", sans-serif;
    font-size: 8.5pt;
    line-height: 1.33;
    color: #1f2937;
}
h1 {
    font-size: 13.5pt;
    color: #0f294a;
    border-bottom: 1.5px solid #1f77b4;
    padding-bottom: 3pt;
    margin-top: 0;
    margin-bottom: 6pt;
}
h2 {
    font-size: 10.8pt;
    color: #123c69;
    margin-top: 9pt;
    margin-bottom: 3.5pt;
    border-bottom: 0.7px solid #cbd5e1;
    padding-bottom: 1.5pt;
    page-break-after: avoid;
}
h3 {
    font-size: 9.5pt;
    color: #1e40af;
    margin-top: 7pt;
    margin-bottom: 2.5pt;
    page-break-after: avoid;
}
p, li {
    margin-top: 2pt;
    margin-bottom: 3pt;
}
ul, ol {
    padding-left: 15pt;
    margin-top: 2.5pt;
    margin-bottom: 4pt;
}
code {
    font-family: "Courier New", monospace;
    font-size: 7.8pt;
    background-color: #f1f5f9;
    padding: 0.5pt 2pt;
}
table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    margin-top: 3.5pt;
    margin-bottom: 5pt;
    font-size: 7.4pt;
}
th {
    background-color: #eef4fb;
    color: #0f294a;
    font-weight: bold;
    border: 0.5px solid #94a3b8;
    padding: 2.5pt 3pt;
    text-align: center;
}
td {
    border: 0.4px solid #cbd5e1;
    padding: 2.2pt 3pt;
    text-align: center;
    vertical-align: middle;
}
td:first-child, th:first-child {
    text-align: left;
}
.fig-box {
    page-break-inside: avoid;
    break-inside: avoid;
    margin-top: 5pt;
    margin-bottom: 5pt;
    text-align: center;
}
.fig-box img {
    display: block;
    width: 470pt;
    height: auto;
    border: 0.5px solid #cbd5e1;
    margin: 0 auto 2.5pt auto;
}
.fig-cap {
    font-size: 7.8pt;
    color: #374151;
    text-align: left;
    margin-top: 2pt;
}
a {
    color: #1d4ed8;
    text-decoration: none;
}
hr {
    border: none;
    border-top: 0.7px solid #cbd5e1;
    margin: 7pt 0;
}
"""


def main():
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Strip file:/// absolute prefixes in PDF text links so filenames stay tidy
    md_clean = re.sub(r"\]\(file:///[^)]+/([^/)]+)\)", r"](\1)", md_text)

    # Convert inline LaTeX spans cleanly to HTML entities/subscripts
    replacements = {
        r"$\lambda = 6.0$": "&lambda; = 6.0",
        r"$\lambda(t)$": "&lambda;(t)",
        r"$\lambda$": "&lambda;",
        r"$L_{\text{joint}} = L_B + |L_E - \lambda|$": "<i>L<sub>joint</sub> = L<sub>B</sub> + &#124;L<sub>E</sub> &minus; &lambda;&#124;</i>",
        r"$L_B + \|L_E - \lambda\|$": "<i>L<sub>B</sub> + &#124;L<sub>E</sub> &minus; &lambda;&#124;</i>",
        r"$L_B + |L_E - \lambda|$": "<i>L<sub>B</sub> + &#124;L<sub>E</sub> &minus; &lambda;&#124;</i>",
        r"$\tau_E$": "&tau;<sub>E</sub>",
        r"$\rho_s \in [0, 0.99]$": "&rho;<sub>s</sub> &isin; [0, 0.99]",
        r"$\rho_s = 0.50$": "&rho;<sub>s</sub> = 0.50",
        r"$\rho_s = 0.75$": "&rho;<sub>s</sub> = 0.75",
        r"$\rho_s = 0.99$": "&rho;<sub>s</sub> = 0.99",
        r"$\rho_s$": "&rho;<sub>s</sub>",
    }
    for k, v in replacements.items():
        md_clean = md_clean.replace(k, v)

    html_body = markdown.markdown(md_clean, extensions=["tables", "fenced_code"])

    # Keep each image together with its italic Figure caption inside a non-breaking box
    html_body = re.sub(
        r"<p>(<img [^>]+/>)</p>\s*<p>(<em>Figure .*?)</p>",
        r'<div class="fig-box">\1<div class="fig-cap">\2</div></div>',
        html_body,
        flags=re.DOTALL,
    )
    # Put each 3-panel wide figure cleanly at the top of a page so PyMuPDF renders full width
    html_body = html_body.replace(
        '<div class="fig-box"><img alt="Model A vs SecureDSCV2 Performance Comparison"',
        '<div class="fig-box" style="page-break-before: always;"><img alt="Model A vs SecureDSCV2 Performance Comparison"',
    )
    html_body = html_body.replace(
        '<div class="fig-box"><img alt="Model A vs SecureDSCV2 Capabilities"',
        '<div class="fig-box" style="page-break-before: always;"><img alt="Model A vs SecureDSCV2 Capabilities"',
    )

    html_full = f"<html><head><style>{CSS}</style></head><body>{html_body}</body></html>"

    arch = pymupdf.Archive(ROOT_DIR)
    story = pymupdf.Story(html=html_full, archive=arch)
    writer = pymupdf.DocumentWriter(PDF_PATH)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (30, 28, -30, -28)

    more = True
    page_num = 0
    while more:
        page_num += 1
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    print(f"[Saved PDF] {PDF_PATH} ({page_num} pages)")


if __name__ == "__main__":
    main()
