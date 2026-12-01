"""Parse and clean MedlinePlus Health Topics XML into a JSONL corpus."""

import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from bs4 import BeautifulSoup
from src import config


def html_to_clean_markdown(raw_html: str) -> str:
    """Convert escaped HTML from <full-summary> into clean Markdown-style text."""
    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove trailing NIH attribution lines like <p class="">NIH: ...</p>
    for p in soup.find_all("p"):
        text = p.get_text(" ", strip=True)
        if text.startswith("NIH:"):
            p.decompose()

    # Preserve headings and bullet lists before extracting plain text
    for h in soup.find_all(["h2", "h3", "h4"]):
        h.replace_with(f"\n\n## {h.get_text(' ', strip=True)}\n\n")

    for li in soup.find_all("li"):
        li.replace_with(f"\n- {li.get_text(' ', strip=True)}")

    for p in soup.find_all("p"):
        p.replace_with(f"\n\n{p.get_text(' ', strip=True)}\n\n")

    text = soup.get_text()
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess(
    input_xml: Path = config.RAW_XML_PATH,
    output_jsonl: Path = config.CLEAN_TOPICS_PATH,
    language: str = config.TARGET_LANGUAGE,
) -> dict:
    """Stream-parse MedlinePlus XML and write cleaned topics with metadata to JSONL."""
    input_xml = Path(input_xml)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped_empty = 0

    with open(output_jsonl, "w", encoding="utf-8") as out_f:
        for _, elem in ET.iterparse(input_xml, events=("end",)):
            if elem.tag != "health-topic":
                continue

            if elem.attrib.get("language") != language:
                elem.clear()
                continue

            raw_summary = elem.findtext("full-summary") or ""
            clean_text = html_to_clean_markdown(raw_summary) if raw_summary.strip() else ""

            if not clean_text:
                skipped_empty += 1
                elem.clear()
                continue

            aliases = sorted({
                t.text.strip()
                for tag in ("also-called", "see-reference")
                for t in elem.findall(tag)
                if t.text and t.text.strip()
            })

            record = {
                "topic_id": elem.attrib.get("id"),
                "title": elem.attrib.get("title", "").strip(),
                "url": elem.attrib.get("url", "").strip(),
                "language": language,
                "date_created": elem.attrib.get("date-created", "").strip(),
                "meta_desc": elem.attrib.get("meta-desc", "").strip(),
                "primary_institute": (elem.findtext("primary-institute") or "").strip(),
                "groups": [g.text.strip() for g in elem.findall("group") if g.text],
                "mesh_terms": [
                    d.text.strip()
                    for d in elem.findall("./mesh-heading/descriptor")
                    if d.text
                ],
                "aliases": aliases,
                "text": clean_text,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            elem.clear()

    print(
        f"Done: wrote {written} topics to {output_jsonl} "
        f"(skipped {skipped_empty} without summary)."
    )
    return {"written": written, "skipped_empty": skipped_empty}


if __name__ == "__main__":
    preprocess()