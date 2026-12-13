"""Blind preprocessing, sanitization, cryptographic shuffling, and leakage auditing.

Ensures zero leakage of author identities, affiliations, venues, publication status,
copyright blocks, award badges, URLs, emails, or OpenReview decisions into evaluator prompts.
"""

from __future__ import annotations

import json
import re
import secrets
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

# ---------------------------------------------------------------------------
# Leakage audit patterns (must have ZERO matches after sanitization)
# ---------------------------------------------------------------------------

AUDIT_PATTERNS: dict[str, re.Pattern[str]] = {
    "venue_banner": re.compile(
        r"(?i)\b(?:"
        r"published\s+as\s+a\s+conference\s+paper|"
        r"under\s+review\s+as\s+a\s+conference\s+paper|"
        r"accepted\s+(?:at|to|for\s+publication\s+in)|"
        r"proceedings\s+of\s+the\s+\d*(?:st|nd|rd|th)?|"
        r"international\s+symposium\s+on\s+computer\s+architecture|"
        r"architectural\s+support\s+for\s+programming\s+languages|"
        r"international\s+symposium\s+on\s+microarchitecture|"
        r"high[- ]performance\s+computer\s+architecture|"
        r"international\s+conference\s+on\s+learning\s+representations|"
        r"neural\s+information\s+processing\s+systems|"
        r"international\s+conference\s+on\s+machine\s+learning"
        r")\b"
    ),
    "venue_acronym": re.compile(
        r"\b(?:ICLR|NeurIPS|NIPS|ICML|ISCA|ASPLOS|MICRO|HPCA|CVPR|ECCV|ICCV|ACL|EMNLP|OSDI|SOSP|SIGMOD|VLDB|DAC|ISSCC|ICCAD|DATE|CHI|CCS|AAAI|IJCAI|KDD|SIGGRAPH|USENIX|NDSS)\b"
    ),
    "publisher_copyright": re.compile(
        r"(?i)(?:"
        r"©\s*\d{4}|"
        r"copyright\s*(?:©|\(c\))?\s*\d{4}|"
        r"permission\s+to\s+make\s+digital\s+or\s+hard\s+copies|"
        r"acm\s+reference\s+format|"
        r"authorized\s+licensed\s+use\s+limited\s+to|"
        r"acm\s+isbn|97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}|"
        r"\bdoi\s*[:/]?\s*10\.\d{4,9}/|"
        r"10\.(?:1145|1109)/\S+"
        r")"
    ),
    "award_or_decision": re.compile(
        r"(?i)\b(?:"
        r"best\s+paper(?:\s+award|\s+nominee|\s+finalist)?|"
        r"distinguished\s+paper|"
        r"honorable\s+mention|"
        r"oral\s+presentation|"
        r"spotlight\s+presentation|"
        r"artifact\s+(?:evaluated|available|functional|reusable)|"
        r"accept\s*\((?:poster|oral|spotlight)\)"
        r")\b"
    ),
    "arxiv_stamp": re.compile(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"(?i)(?:https?://\S+|www\.\S+|github\.com/\S+|huggingface\.co/\S+|gitlab\.com/\S+)"),
}

# Journal metadata can appear inside a page column, not only in the margins.
_JOURNAL_DATE = re.compile(
    r"(?im)^[ \t]*(?:received|accepted|published(?: online)?)\b[ \t]*:?[ \t]*"
    r"(?=\d|[A-Z][a-z]+\s+\d)[^\n]{0,38}\b(?:19|20)\d{2}\b[^\n]*$"
)
_JOURNAL_AUTHOR = re.compile(
    r"(?m)^[^\n]{0,260}\b[A-Z][^\W\d_]+[ \t]+[A-Z][^\W\d_]+[¹²³⁴⁵⁶⁷⁸⁹0-9]+"
    r"(?:\s*[,✉†‡*&]|\s+and\s+)[^\n]{0,320}$"
)
_JOURNAL_END = re.compile(
    r"(?im)^(?:online content|data availability|author contributions|"
    r"peer review information|correspondence and requests for materials|"
    r"acknowledgements?|acknowledgments?|competing interests)\b"
)
_NATURE_DOI = re.compile(r"(?i)10\.1038/s41586-\d{3}-\d{4,6}-[a-z0-9]\b")


def _journal_hidden_blocks(doc) -> dict[int, list[tuple]]:
    """Use the same block boundaries for PDF text and rendered evidence.

    Nature places the bibliography before Methods. Resume at Methods, then
    drop end matter up to the extended figures. Never decide from citations
    to Nature alone.
    """
    if not len(doc):
        return {}
    first = doc[0]
    if not any(
        b[1] < first.rect.height * 0.5 and _NATURE_DOI.search(b[4])
        for b in first.get_text("blocks")
    ):
        return {}
    hidden = {}
    skipping = False
    for index in range(min(len(doc), 20)):
        page = doc[index]
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        # Native article layout uses a title, author block and unlabelled abstract.
        # Locate authors using their affiliation markers instead of a line count.
        front_end = 0
        if index == 0:
            for b in blocks:
                if b[1] < page.rect.height * 0.42 and (
                    "✉" in b[4] or _JOURNAL_AUTHOR.search(b[4])
                ):
                    front_end = max(front_end, b[3])
        masks = []
        # Process columns independently of PDF object storage order.
        for b in sorted(blocks, key=lambda b: (b[0] > page.rect.width * 0.49, b[1])):
            txt = b[4].strip()
            if index == 0:
                if (b[1] < front_end or _NATURE_DOI.search(txt) or _JOURNAL_DATE.search(txt)
                        or txt.lower() == "check for updates" or "✉" in txt
                        or (b[1] > page.rect.height * 0.84 and
                            re.search(r"(?i)university|department|institute|e-mail", txt))):
                    masks.append(b)
                continue
            if re.match(r"(?i)^(?:methods|extended data fig)\b", txt):
                skipping = False
            if _JOURNAL_END.match(txt) or re.match(r"(?i)^references\b", txt):
                skipping = True
            if skipping or _JOURNAL_DATE.search(txt) or _NATURE_DOI.search(txt):
                masks.append(b)
        hidden[index] = masks
    return hidden


AUDIT_PATTERNS.update({
    "publication_date": _JOURNAL_DATE,
    "publication_contact": re.compile(r"(?im)^(?:peer review information|correspondence and requests for materials|check for updates)\b"),
    "journal_doi": re.compile(r"(?im)^[ \t]*(?:doi:\s*)?10\.1038/s41586-\d{3}-\d{4,6}-[a-z0-9]\b"),
})

# Patterns stripped during sanitization
_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)^\s*(?:published|under\s+review|preprint|accepted)\s+as\s+a\s+conference\s+paper.*$"),
    re.compile(r"(?i)^\s*preprint\.?\s*(?:under\s+review|work\s+in\s+progress)?\.?\s*$"),
    re.compile(r"(?i)^\s*(?:ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|OSDI|SOSP|DAC)\s*[’'\-]?\s*\d{2,4}.*$"),
    re.compile(r"(?i)^\s*\d{4}\s+(?:IEEE|ACM)\b.*$"),
    re.compile(r"(?i)^\s*(?:ACM\s+Reference\s+Format|CCS\s+Concepts|Keywords)\s*:?.*$"),
    re.compile(r"(?i)^.*\bACM,\s+New\s+York,\s+NY,\s+USA\b.*$"),
    re.compile(r"(?i)^\s*\d{4},\s+[A-Za-z\-\s]+,\s+(?:USA|Netherlands|Japan|Republic of Korea|Korea|Germany|France|Canada|China|Italy|Spain|United Kingdom|UK|Austria|Switzerland)\..*$"),
    re.compile(r"(?i)^\s*Permission\s+to\s+make\s+digital\s+or\s+hard\s+copies.*$"),
    re.compile(r"(?i)^\s*(?:©|Copyright)\s*(?:\d{4}|by\s+the\s+author).*$"),
    re.compile(r"(?i)^\s*Authorized\s+licensed\s+use\s+limited\s+to.*$"),
    re.compile(r"(?i)^\s*(?:ACM\s+)?ISBN\b.*$"),
    re.compile(r"(?i)^\s*(?:https?://)?(?:dx\.)?doi\.org/\S+.*$"),
    re.compile(r"(?i)^\s*arXiv\s*:\s*\d{4}\.\d{4,5}.*$"),
    re.compile(r"(?i)^\s*Manuscript\s+submitted\s+to\s+ACM.*$"),
    re.compile(r"(?i)^\s*This\s+work\s+is\s+licensed\s+under\s+a\s+Creative\s+Commons.*$"),
    re.compile(r"(?i)^\s*(?:Best\s+Paper|Distinguished\s+Paper|Honorable\s+Mention|Artifact\s+(?:Evaluated|Available|Functional|Reusable)).*$"),
    re.compile(r"(?i)^.*\bsubmission\s*#?\d+.*(?:confidential|do\s+not\s+distribute).*$"),
    re.compile(r"(?i)^\s*[\*∗†‡§¶]?\s*(?:the\s+)?authors?\s+contributed\s+equally.*$"),
    re.compile(r"^\s*(?:19|20)\d{2}\.?\s*$"),  # orphan bare year lines (e.g. "2027.")
    # Note: bare page numbers are stripped geometrically in page top/bottom margins inside
    # blind_pdf_file() rather than globally here, so stacked LaTeX fraction denominators
    # (e.g. "\gamma / 2" extracted as "γ\n2") inside display equations are never deleted.
]

# Section headers that terminate the main body (everything from here onward is stripped)
_SPACED_TERMINAL_HEADERS = "|".join(
    r"[^\S\r\n]+".join(header)
    for header in ("references", "acknowledgments", "acknowledgements", "appendix", "bibliography")
)
_TERMINAL_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*\r?\n[^\S\r\n]*)?"
    r"(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*|(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*)?"
    r"(?P<header>"
    r"(?:"
    r"acknowledg(?:e)?ments?|"
    r"references|bibliography|"
    r"funding(?:\s+and\s+acknowledg(?:e)?ments?)?|"
    r"author\s+contributions?|"
    r"competing\s+interests?|"
    r"ethics\s+statement|"
    r"reproducibility\s+statement|"
    r"broader\s+impact|"
    r"artifact\s+appendix|"
    r"appendix\b|"
    rf"{_SPACED_TERMINAL_HEADERS}"
    r")[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_INLINE_TERMINAL_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:REFERENCES|ACKNOWLEDG(?:E)?MENTS)[:.]?[^\S\r\n]+\S"
)

# Abstract header detector
_ABSTRACT_RE = re.compile(
    r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?abstract(?:\*{2})?\s*(?:[—–:\-]\s*|\n|$)"
)


@dataclass
class RawPaper:
    """Unblinded paper record prior to sanitization."""

    paper_id: str
    title: str
    raw_text: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    source_path: str = ""
    venue: str = ""
    year: int | None = None
    label: str = ""  # e.g., 'accept', 'reject', 'best_paper', 'regular', 'candidate'
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlindedPaper:
    """Sanitized, anonymized paper safe to pass to an offline evaluator."""

    anon_id: str
    blind_text: str
    char_count: int
    audit_passed: bool
    audit_findings: list[str] = field(default_factory=list)


@dataclass
class SealedPool:
    """A shuffled blind cohort plus its sealed identity map (never passed to evaluator)."""

    papers: list[BlindedPaper]
    key_map: dict[str, dict[str, Any]]  # anon_id -> ground truth info
    candidate_anon_id: str | None = None

    def save(self, arena_dir: str | Path, sealed_dir: str | Path | None = None) -> tuple[Path, Path]:
        """Write blind papers to `arena_dir` and sealed ground-truth map to `sealed_dir`."""
        arena = Path(arena_dir)
        arena.mkdir(parents=True, exist_ok=True)
        sealed = Path(sealed_dir) if sealed_dir else arena.parent / f"{arena.name}_sealed"
        sealed.mkdir(parents=True, exist_ok=True)

        for p in self.papers:
            (arena / f"{p.anon_id}.md").write_text(p.blind_text, encoding="utf-8")

        manifest_path = sealed / "sealed_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "candidate_anon_id": self.candidate_anon_id,
                    "key_map": self.key_map,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return arena, manifest_path


def extract_pdf_text_geometry_clean(pdf_path: str | Path, max_pages: int = 20) -> tuple[str, list[str], str]:
    """Extract PDF text using PyMuPDF block geometry, stripping running headers/footers.

    Returns:
        (cleaned_text, detected_metadata_authors, detected_metadata_title)
    """
    doc = pymupdf.open(str(pdf_path))
    hidden = _journal_hidden_blocks(doc)
    meta = doc.metadata or {}
    meta_title = (meta.get("title") or "").strip()
    if not meta_title and len(doc):
        lines = []
        for block in doc[0].get_text("dict", sort=True)["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                if re.match(r"^(abstract|(?:1\.?\s+)?introduction)\b", text, re.I):
                    break
                if not _looks_like_banner_or_venue(text):
                    lines.append((text, max(s["size"] for s in spans)))
            else:
                continue
            break

        if lines:
            largest = max(size for _, size in lines)
            if any(size < largest - 0.5 for _, size in lines):
                meta_title = " ".join(
                    text for text, size in lines if size >= largest - 0.5
                )
    meta_author_str = (meta.get("author") or "").strip()

    # Parse author names from PDF metadata (if present) for subsequent scrubbing
    meta_authors: list[str] = []
    if meta_author_str:
        # Remove parenthesized affiliations like "(University of California, ...)"
        cleaned_meta = re.sub(r"\([^)]*\)", "", meta_author_str)
        for part in re.split(r"[,;&]|\band\b", cleaned_meta):
            name = part.strip()
            if 2 <= len(name.split()) <= 5 and len(name) >= 5:
                meta_authors.append(name)

    page_blocks_text: list[list[str]] = []
    line_page_counts: Counter[str] = Counter()

    num_pages = min(len(doc), max_pages)
    for page_idx in range(num_pages):
        page = doc[page_idx]
        h = float(page.rect.height) or 792.0
        w = float(page.rect.width) or 612.0
        blocks = page.get_text("blocks")

        # On page 0, detect where the two-column body starts (Abstract / Intro) so right-column
        # figures or prose at the same height never sort ahead of the left-column Abstract.
        page0_body_y0: float | None = None
        if page_idx == 0:
            for b in blocks:
                if len(b) < 7 or b[6] != 0:
                    continue
                btxt = str(b[4]).strip()
                if re.match(r"(?i)^(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", btxt):
                    by0 = float(b[1])
                    if page0_body_y0 is None or by0 < page0_body_y0:
                        page0_body_y0 = by0

        # Keep text blocks (type == 0), filter top/bottom margin running headers/footers on pages > 0
        kept: list[tuple[float, float, str]] = []
        seen_on_page: set[str] = set()
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            x0, y0, x1, y1, txt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
            if b in hidden.get(page_idx, ()):
                continue
            txt_clean = txt.strip()
            if not txt_clean:
                continue

            # Geometric header/footer filter:
            # - On page 1 (idx 0): strip extreme top proceedings banner (y1 < 0.065*h) & bottom footer (y0 > 0.92*h)
            # - On pages 2+: strip top running headers (y1 < 0.085*h) & bottom footers (y0 > 0.915*h)
            is_bare_page_num = bool(re.match(r"^\s*\d{1,4}\s*$", txt_clean))
            if is_bare_page_num and (y1 < 0.12 * h or y0 > 0.87 * h):
                continue
            if page_idx == 0:
                if y1 < 0.065 * h and _looks_like_banner_or_venue(txt_clean):
                    continue
                if y0 > 0.91 * h and (
                    _looks_like_copyright_or_footer(txt_clean) or len(txt_clean) < 120
                ):
                    continue
                # ACM copyright box often sits bottom-left of page 1 (x1 < 0.55*w and y0 > 0.70*h)
                if y0 > 0.65 * h and _looks_like_copyright_or_footer(txt_clean):
                    continue
            else:
                if y1 < 0.088 * h and not (hidden and txt_clean == "Methods"):
                    continue
                if y0 > 0.915 * h:
                    continue

            kept.append((x0, x1, y0, txt_clean))

            for ln in txt_clean.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if 4 <= len(norm_ln) <= 120:
                    seen_on_page.add(norm_ln)

        for ln in seen_on_page:
            line_page_counts[ln] += 1

        # Detect whether this page is genuinely two-column before applying column-bucket sorting.
        # On single-column pages (ICLR, NeurIPS, arXiv theory preprints), keep strict top-to-bottom
        # y0 reading order so centered short display equations stay inline with their paragraphs!
        preamble_cutoff = (page0_body_y0 - 0.005 * h) if page0_body_y0 is not None else (0.24 * h)
        left_prose = sum(
            1
            for x0, x1, y0, txt_clean in kept
            if (page_idx > 0 or y0 >= preamble_cutoff)
            and x0 < 0.45 * w
            and x1 < 0.55 * w
            and len(txt_clean) >= 80
        )
        right_prose = sum(
            1
            for x0, x1, y0, txt_clean in kept
            if (page_idx > 0 or y0 >= preamble_cutoff)
            and x0 > 0.46 * w
            and len(txt_clean) >= 80
        )
        is_two_col_page = left_prose >= 2 and right_prose >= 2

        ordered: list[tuple[int, float, str]] = []
        for x0, x1, y0, txt_clean in kept:
            if not is_two_col_page:
                col_key = 0
            else:
                is_left = x0 < 0.45 * w and x1 < 0.56 * w
                is_right = x0 > 0.44 * w
                col_key = 0 if (not is_left and not is_right) else (1 if is_left else 2)
                if page_idx == 0 and y0 < preamble_cutoff:
                    col_key = 0
            ordered.append((col_key, y0, txt_clean))
        ordered.sort(key=lambda t: (t[0], t[1]))

        page_blocks_text.append([t[2] for t in ordered])

    doc.close()

    # Drop any line repeated across >= 3 pages (running headers / footers that survived geometric bounds)
    repeated_lines = {ln for ln, cnt in line_page_counts.items() if cnt >= 3}

    out_pages: list[str] = []
    for blocks in page_blocks_text:
        cleaned_blocks: list[str] = []
        for blk in blocks:
            lines = []
            for ln in blk.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if norm_ln in repeated_lines:
                    continue
                lines.append(ln)
            if lines:
                cleaned_blocks.append("\n".join(lines))
        if cleaned_blocks:
            out_pages.append("\n\n".join(cleaned_blocks))

    full_text = "\n\n".join(out_pages)
    # Rejoin hyphenated line breaks from two-column PDFs (e.g., "architec-\nture" -> "architecture")
    full_text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", full_text)
    return full_text, meta_authors, meta_title


def _looks_like_banner_or_venue(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?:IEEE|ACM|ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|Proceedings|Symposium|Conference|Preprint|arXiv|Under review|Published as)",
            text,
        )
    )


def _looks_like_copyright_or_footer(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?:Permission to make digital|ACM Reference Format|ISBN|DOI|10\.1145|10\.1109|Copyright|©|Authorized licensed use|Creative Commons|Corresponding author|equal contribution|@|\bIEEE\b)",
            text,
        )
    )


def _extract_names_from_preamble(preamble: str, *, title: str = "") -> list[str]:
    """Heuristically extract author names from the stripped title-to-abstract preamble."""
    names: list[str] = []
    title_norm = re.sub(r"\s+", " ", title or "").strip().lower()
    skip_words = {
        "university", "institute", "college", "school", "department", "laboratory",
        "lab", "center", "centre", "research", "corporation", "corp", "inc", "ltd",
        "google", "microsoft", "meta", "nvidia", "intel", "amd", "alibaba", "tencent",
        "huawei", "samsung", "amazon", "apple", "ibm", "china", "usa", "united",
        "states", "kingdom", "japan", "korea", "germany", "france", "canada",
        "switzerland", "beijing", "shanghai", "california", "massachusetts",
        "computer", "science", "engineering", "electrical", "integrated", "circuits",
        "abstract", "keywords", "introduction", "preprint", "anonymous", "authors",
        "speculative", "decoding", "parallel", "architecture", "accelerator", "memory",
        "system", "systems", "network", "networks", "model", "models", "learning",
        "computing", "processing", "hardware", "software", "cache", "hybrid", "bonding",
        "dynamic", "refresh", "thermal", "scaling", "digital", "agent", "swarms",
        "edge", "bandwidth", "efficient", "adaptive", "computation", "proactive",
        "streaming", "inference", "training", "quantization", "transformer", "attention",
    }
    for ln in preamble.splitlines():
        ln = re.sub(r"[∗*†‡§¶0-9,]+", " ", ln).strip()
        if not ln or "@" in ln or "http" in ln.lower() or ":" in ln:
            continue
        words = ln.split()
        if 2 <= len(words) <= 4:
            cand = " ".join(words)
            if title_norm and cand.lower() in title_norm:
                continue
            # Check title-case name heuristic
            if all(w[0].isupper() and w.isalpha() and len(w) >= 2 for w in words):
                if not any(w.lower() in skip_words for w in words):
                    names.append(cand)
    return names


def _strip_preamble_keep_from_abstract(
    text: str, explicit_abstract: str = "", title: str = ""
) -> tuple[str, str, list[str]]:
    """Strip title/author/affiliation preamble and split into (abstract, body, preamble_names)."""
    m = _ABSTRACT_RE.search(text)
    preamble_names: list[str] = []
    if m:
        preamble = text[: m.start()]
        # Skip the first 2 lines (likely title) when extracting author names from preamble
        preamble_lines = [l for l in preamble.splitlines() if l.strip()]
        if len(preamble_lines) > 2:
            preamble_names = _extract_names_from_preamble("\n".join(preamble_lines[1:]), title=title)
        rest = text[m.end() :].strip()
    else:
        # Fallback: drop first 12 lines if they contain emails/affiliations
        lines = text.splitlines()
        cut = 0
        for i, ln in enumerate(lines[:35]):
            if re.search(r"(?i)^\s*(?:#{1,3}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b", ln):
                cut = i
                break
        if cut > 0:
            preamble_names = _extract_names_from_preamble("\n".join(lines[1:cut]), title=title)
            rest = "\n".join(lines[cut:]).strip()
        else:
            rest = text.strip()

    # Split abstract from introduction/body if possible
    intro_m = re.search(
        r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b.*$",
        rest,
    )
    if intro_m and intro_m.start() < 4500:
        abstract_text = rest[: intro_m.start()].strip()
        body_text = rest[intro_m.start() :].strip()
    elif explicit_abstract:
        abstract_text = explicit_abstract.strip()
        body_text = rest
    else:
        # Take first ~1500 chars or first 2 paragraphs as abstract
        paras = [p.strip() for p in re.split(r"\n\s*\n", rest) if p.strip()]
        if len(paras) >= 2 and len(paras[0]) <= 2500:
            abstract_text = paras[0]
            body_text = "\n\n".join(paras[1:])
        else:
            abstract_text = rest[:1500].strip()
            body_text = rest[1500:].strip()

    return abstract_text, body_text, preamble_names


def _strip_terminal_sections(text: str) -> str:
    """Truncate text at Acknowledgments / References / Appendix / Funding."""
    # Only strip if the match appears after the first 20% of the document (avoid TOC false hits)
    min_pos = int(0.20 * len(text))
    earliest = len(text)
    for match in _TERMINAL_SECTION_RE.finditer(text):
        if match.start("header") >= min_pos:
            earliest = match.start()
            break
    inline_min_pos = int(0.35 * len(text))
    for match in _INLINE_TERMINAL_SECTION_RE.finditer(text):
        if match.start() >= inline_min_pos:
            earliest = min(earliest, match.start())
            break
    return text[:earliest].strip()


def _sanitize_text_block(
    text: str,
    *,
    known_authors: list[str] | None = None,
    title_to_scrub: str | None = None,
) -> str:
    """Apply aggressive multi-pass sanitization to remove all identifying/venue/award cues."""
    # Pass 1: Protect technical standards before stripping publisher acronyms
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", "FP-754", text)
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", "STD-802", text)

    # Pass 2: Drop entire lines matching copyright / proceedings / award / arXiv banners
    cleaned_lines: list[str] = []
    skip_acm_ref_block = False
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"(?i)^(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?", s):
            skip_acm_ref_block = True
            continue
        if skip_acm_ref_block:
            if not s or re.match(r"(?i)^(?:#{1,3}\s*|\d+\.?\s+|[IVX]+\.?\s+)?(?:1\s+)?Introduction\b", s):
                skip_acm_ref_block = False
            else:
                # End block after short copyright/citation lines
                if len(s) > 220 and not _looks_like_copyright_or_footer(s):
                    skip_acm_ref_block = False
                else:
                    continue

        if any(p.match(s) for p in _LINE_DROP_PATTERNS):
            continue
        # Drop lines that are predominantly emails or copyright notices
        if _looks_like_copyright_or_footer(s) and len(s) < 260:
            if re.search(
                r"(?i)(?:Permission to make|ACM ISBN|10\.1145|10\.1109|Authorized licensed|Copyright|©|Creative Commons|Reference Format|Corresponding author)",
                s,
            ):
                continue
        cleaned_lines.append(ln)

    text = "\n".join(cleaned_lines)

    # Pass 3: Inline redactions (URLs including line-wrapped URLs, emails, arXiv IDs, DOIs, copyright snippets, awards, venues)
    text = re.sub(r"(?i)https?:\s*\n\s*//\S+", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)(?:https?://\S+|www\.\S+)", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)(?:github|gitlab|huggingface)\.(?:com|co)/\S+", "[ANONYMIZED_URL]", text)
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[ANONYMIZED_EMAIL]", text)
    text = re.sub(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", "[PREPRINT_ID]", text)
    text = re.sub(r"(?i)\bdoi\s*[:/]?\s*10\.\d{4,9}/\s*\S*", "[DOI_REDACTED]", text)
    text = re.sub(r"10\.(?:1145|1109)/\s*\S*", "[DOI_REDACTED]", text)
    text = re.sub(r"(?i)97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}(?:-[0-9X])?", "[ISBN_REDACTED]", text)
    text = re.sub(r"(?i)©\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)copyright\s*(?:©|\(c\))?\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)permission\s+to\s+make\s+digital\s+or\s+hard\s+copies[^\n]*", "", text)
    text = re.sub(r"(?i)authorized\s+licensed\s+use\s+limited\s+to[^\n]*", "", text)
    text = re.sub(r"(?i)acm\s+reference\s+format[^\n]*", "", text)

    # Redact award & decision markers
    text = AUDIT_PATTERNS["award_or_decision"].sub("[REDACTED]", text)
    text = AUDIT_PATTERNS["venue_banner"].sub("[VENUE]", text)
    text = AUDIT_PATTERNS["venue_acronym"].sub("[VENUE]", text)

    text = _JOURNAL_DATE.sub("", text)
    text = re.sub(r"(?im)^check for updates[ \t]*$", "", text)
    # Pass 4: Scrub known author names (full names >= 5 chars, avoiding tiny 2-letter tokens)
    if known_authors:
        # Sort longest first so full names are scrubbed cleanly
        uniq_authors = sorted(
            {a.strip() for a in known_authors if a and len(a.strip()) >= 5},
            key=len,
            reverse=True,
        )
        for author in uniq_authors:
            # Escape and match flexibly across whitespace
            parts = [re.escape(p) for p in author.split() if len(p) >= 2]
            if len(parts) >= 2:
                pat = re.compile(r"\b" + r"\s+".join(parts) + r"(?![^\W\d_])", flags=re.IGNORECASE)
                text = pat.sub("[AUTHOR]", text)

    # Pass 5: Optionally scrub exact verbatim paper title if requested (prevents title-lookup memorization)
    if title_to_scrub and len(title_to_scrub.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", title_to_scrub.strip())
        # Scrub full title and subtitle if long enough
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        text = t_pat.sub("[MANUSCRIPT_TITLE]", text)

    # Pass 6: Strip control/null characters and normalize excessive whitespace
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def audit_blinding(
    blind_text: str,
    *,
    known_authors: list[str] | None = None,
    forbidden_title: str | None = None,
) -> tuple[bool, list[str]]:
    """Programmatically verify zero leakage of venue, author, copyright, award, or URL cues.

    Returns:
        (passed: bool, findings: list[str])
    """
    findings: list[str] = []
    for match in _JOURNAL_AUTHOR.finditer(blind_text[:1500]):
        if "✉" in match.group() or len(re.findall(r"[A-Za-z][0-9¹²³]+", match.group())) > 1:
            findings.append("author_leak: byline with affiliation markers")
    for name, pat in AUDIT_PATTERNS.items():
        m = pat.search(blind_text)
        if m:
            snippet = blind_text[max(0, m.start() - 25) : min(len(blind_text), m.end() + 25)]
            findings.append(f"{name}: matched {m.group(0)!r} in {snippet!r}")

    if known_authors:
        for author in known_authors:
            author = author.strip()
            parts = [re.escape(p) for p in author.split() if len(p) >= 2]
            if len(parts) >= 2 and len(author) >= 6:
                pat = re.compile(r"\b" + r"\s+".join(parts) + r"(?![^\W\d_])", flags=re.IGNORECASE)
                m = pat.search(blind_text)
                if m:
                    findings.append(f"author_leak: matched {m.group(0)!r}")

    if forbidden_title and len(forbidden_title.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", forbidden_title.strip())
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        if t_pat.search(blind_text):
            findings.append(f"title_leak: verbatim title found ({t_clean[:50]!r})")

    return (len(findings) == 0), findings


def blind_paper(
    paper: RawPaper,
    anon_id: str,
    *,
    max_body_chars: int = 16000,
    max_abstract_chars: int = 2400,
    include_title: bool = False,
    strict: bool = True,
) -> BlindedPaper:
    """Convert a RawPaper into a uniformly formatted, length-equalized BlindedPaper."""
    raw_text = paper.raw_text
    known_authors = list(paper.authors)

    # Extract abstract & body, stripping preamble
    abstract_text, body_text, preamble_names = _strip_preamble_keep_from_abstract(
        raw_text, explicit_abstract=paper.abstract, title=paper.title
    )
    known_authors.extend(preamble_names)

    # Strip references, acknowledgments, funding, appendices
    body_text = _strip_terminal_sections(body_text)

    title_to_scrub = None if include_title else paper.title
    clean_abstract = _sanitize_text_block(
        abstract_text, known_authors=known_authors, title_to_scrub=title_to_scrub
    )[:max_abstract_chars].strip()
    clean_body = _sanitize_text_block(
        body_text, known_authors=known_authors, title_to_scrub=title_to_scrub
    )

    # Uniform length truncation preserving BOTH head (80%) and tail (20%) on clean boundaries
    # so long papers (especially theory papers with later proofs/conclusions) never appear to end
    # abruptly mid-proof and trigger false "missing proofs" flags.
    if len(clean_body) > max_body_chars:
        omission_marker = (
            "\n\n[... middle section omitted due to uniform cohort character budget; "
            "do NOT treat omitted middle/appendix proofs or details as missing ...]\n\n"
        )
        avail = max(400, max_body_chars - len(omission_marker))
        head_budget = int(0.80 * avail)
        tail_budget = avail - head_budget

        head_raw = clean_body[:head_budget]
        last_para = head_raw.rfind("\n\n")
        last_sent = head_raw.rfind(". ")
        if last_para > int(0.80 * head_budget):
            head_part = head_raw[:last_para].strip()
        elif last_sent > int(0.80 * head_budget):
            head_part = head_raw[: last_sent + 1].strip()
        else:
            head_part = head_raw.strip()

        tail_raw = clean_body[-tail_budget:]
        first_para = tail_raw.find("\n\n")
        if 0 < first_para < int(0.25 * tail_budget):
            tail_part = tail_raw[first_para + 2 :].strip()
        else:
            tail_part = tail_raw.strip()

        clean_body = f"{head_part}{omission_marker}{tail_part}"

    sections = [f"# [{anon_id}]"]
    if include_title and paper.title:
        clean_title = _sanitize_text_block(paper.title, known_authors=known_authors)
        sections.append(f"## Title\n{clean_title}")
    sections.append(f"## Abstract\n{clean_abstract}")
    sections.append(f"## Main Body\n{clean_body}")

    blind_text = "\n\n".join(sections)

    passed, findings = audit_blinding(
        blind_text,
        known_authors=known_authors,
        forbidden_title=title_to_scrub,
    )
    if strict and not passed:
        raise ValueError(
            f"Blinding audit FAILED for {paper.paper_id} ({anon_id}): {findings[:5]}"
        )

    return BlindedPaper(
        anon_id=anon_id,
        blind_text=blind_text,
        char_count=len(blind_text),
        audit_passed=passed,
        audit_findings=findings,
    )


def blind_pdf_file(
    pdf_path: str | Path,
    *,
    paper_id: str | None = None,
    title: str = "",
    authors: list[str] | None = None,
    venue: str = "",
    year: int | None = None,
    label: str = "",
) -> RawPaper:
    """Load a PDF file via geometry-aware extraction into a RawPaper ready for blinding."""
    p = Path(pdf_path)
    raw_text, meta_authors, meta_title = extract_pdf_text_geometry_clean(p)
    all_authors = list(authors or []) + meta_authors
    return RawPaper(
        paper_id=paper_id or p.stem,
        title=title or meta_title,
        raw_text=raw_text,
        authors=all_authors,
        source_path=str(p),
        venue=venue,
        year=year,
        label=label,
    )


def create_sealed_pool(
    candidate: RawPaper | None,
    references: list[RawPaper],
    *,
    max_body_chars: int = 16000,
    include_title: bool = False,
    strict: bool = True,
) -> SealedPool:
    """Cryptographically shuffle candidate + reference papers and seal the identity map."""
    items: list[tuple[bool, RawPaper]] = [(False, r) for r in references]
    if candidate is not None:
        items.append((True, candidate))

    rng = secrets.SystemRandom()
    rng.shuffle(items)

    blinded_papers: list[BlindedPaper] = []
    key_map: dict[str, dict[str, Any]] = {}
    candidate_anon_id: str | None = None

    for idx, (is_cand, raw) in enumerate(items, start=1):
        anon_id = f"Paper_{idx:02d}"
        bp = blind_paper(
            raw,
            anon_id,
            max_body_chars=max_body_chars,
            include_title=include_title,
            strict=strict,
        )
        blinded_papers.append(bp)
        key_map[anon_id] = {
            "paper_id": raw.paper_id,
            "is_candidate": is_cand,
            "title": raw.title,
            "venue": raw.venue,
            "year": raw.year,
            "label": raw.label,
            "source_path": raw.source_path,
            "char_count": bp.char_count,
            "audit_passed": bp.audit_passed,
        }
        if is_cand:
            candidate_anon_id = anon_id

    return SealedPool(
        papers=blinded_papers,
        key_map=key_map,
        candidate_anon_id=candidate_anon_id,
    )


def render_blind_page_montages(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    max_montages: int = 3,
    dpi: int = 110,
    tile_max_width: int = 650,
) -> list[Path]:
    """Render strictly blinded interior PDF pages (figures, tables, plots) into compact 2x2 JPEG montages.

    Blinding guarantees:
    - Always skips Page 0 (title, author block, affiliation, venue banner, submission header, copyright box).
    - Stops at References / Bibliography / Acknowledgments / Funding / Appendix; if a terminal section
      begins mid-page, paints a solid white mask from that heading to the bottom of the page.
    - White-masks top 9%, bottom 9%, left 6%, and right 6% margins on every rendered page to eliminate
      running headers, conference footers, DOIs, page numbers, and submission margin line numbers.
    """
    from PIL import Image, ImageDraw

    pdf_p = Path(pdf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(pdf_p))
    n_pages = len(doc)
    if n_pages <= 1:
        doc.close()
        return []

    page_imgs: list[Image.Image] = []
    hidden = _journal_hidden_blocks(doc)
    max_interior = max_montages * 4

    for page_idx in range(1, min(n_pages, 1 + max_interior)):
        page = doc[page_idx]
        h_pt = float(page.rect.height) or 792.0
        masks = hidden.get(page_idx, ())
        blocks = [b for b in page.get_text("blocks") if b not in masks]
        if masks and not any(b[6] == 0 and 0.09*h_pt < b[3] and b[1] < 0.91*h_pt for b in blocks):
            continue

        # Check if a terminal section (Acknowledgments / References / Appendix) starts on this page
        term_y0_frac: float | None = None
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            btxt = str(b[4]).strip()
            if _TERMINAL_SECTION_RE.search(btxt):
                y0_f = float(b[1]) / h_pt
                if term_y0_frac is None or y0_f < term_y0_frac:
                    term_y0_frac = y0_f

        # If terminal section begins near top of page (y0 < 15%), stop before this page completely
        if term_y0_frac is not None and term_y0_frac < 0.15:
            break

        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        w, h = img.size
        draw = ImageDraw.Draw(img)

        for x0, y0, x1, y1, *_ in masks:
            scale = dpi / 72
            draw.rectangle((x0*scale-2, y0*scale-2, x1*scale+2, y1*scale+2), fill="white")

        # Mask running headers/footers and side margins (line numbers / marginalia)
        draw.rectangle([0, 0, w, int(0.09 * h)], fill="white")
        draw.rectangle([0, int(0.91 * h), w, h], fill="white")
        draw.rectangle([0, 0, int(0.06 * w), h], fill="white")
        draw.rectangle([int(0.94 * w), 0, w, h], fill="white")

        # Mask any mid-page Acknowledgments / References / Appendix region and stop afterward
        if term_y0_frac is not None:
            cut_px = max(int(0.09 * h), int((term_y0_frac - 0.01) * h))
            draw.rectangle([0, cut_px, w, h], fill="white")
            page_imgs.append(img)
            break

        page_imgs.append(img)

    doc.close()
    if not page_imgs:
        return []

    montages: list[Path] = []
    for g in range(0, len(page_imgs), 4):
        chunk = page_imgs[g : g + 4]
        tw = max(im.width for im in chunk)
        th = max(im.height for im in chunk)
        scale = min(1.0, float(tile_max_width) / max(tw, 1))
        sw, sh = max(1, int(tw * scale)), max(1, int(th * scale))
        cols = 2 if len(chunk) > 1 else 1
        rows = 2 if len(chunk) > 2 else 1
        grid = Image.new("RGB", (sw * cols, sh * rows), "white")
        for idx, im in enumerate(chunk):
            r_im = im.resize((sw, sh), Image.Resampling.LANCZOS)
            gx = (idx % cols) * sw
            gy = (idx // cols) * sh
            grid.paste(r_im, (gx, gy))
        out_p = out / f"page_m{len(montages) + 1}.jpg"
        grid.save(out_p, format="JPEG", quality=82)
        montages.append(out_p)
    return montages


def compute_equalized_cohort_budget(
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    max_montages: int = 3,
    length_headroom: float = 1.15,
) -> tuple[int, int]:
    """Compute uniform (body_chars, max_montages) caps matched to the reference venue's page format.

    Prevents a long draft (e.g., 13-page preprint) from getting 2x more text and 3x more page
    montages than short-format conference peers (e.g., 6-page DAC/ASP-DAC/DATE papers).
    """
    if not references:
        return max_body_chars, max_montages

    ref_chars: list[int] = []
    ref_pages: list[int] = []
    for r in references:
        bp = blind_paper(r, "Paper_00", max_body_chars=max_body_chars, include_title=False, strict=False)
        ref_chars.append(bp.char_count)
        if r.source_path and Path(r.source_path).suffix.lower() == ".pdf" and Path(r.source_path).exists():
            try:
                with pymupdf.open(str(r.source_path)) as doc:
                    ref_pages.append(len(doc))
            except Exception:
                pass

    med_chars = sorted(ref_chars)[len(ref_chars) // 2]
    eff_chars = min(max_body_chars, max(12000, int(round(med_chars * length_headroom))))

    eff_montages = max_montages
    if ref_pages:
        med_pages = sorted(ref_pages)[len(ref_pages) // 2]
        if med_pages <= 7:
            eff_montages = min(max_montages, 1)
        elif med_pages <= 11:
            eff_montages = min(max_montages, 2)
    return eff_chars, eff_montages
