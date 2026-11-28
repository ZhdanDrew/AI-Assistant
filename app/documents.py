import csv
import io
import re
from pathlib import Path

from .language import language

TYPES = {
    ".pdf",
    ".docx",
    ".pptx",
    ".txt",
    ".md",
    ".csv",
    ".xlsx",
    ".jpg",
    ".jpeg",
    ".png",
}


class PasswordRequired(ValueError):
    pass


def ocr(image):
    from .models import roots
    import pymupdf

    for root in roots():
        data = root / "tessdata"
        if all(
            (data / (lang + ".traineddata")).is_file() for lang in ("eng", "rus", "ukr")
        ):
            rgb = image.convert("RGB")
            pix = pymupdf.Pixmap(
                pymupdf.csRGB, rgb.width, rgb.height, rgb.tobytes(), False
            )
            pdf = pix.pdfocr_tobytes(language="eng+rus+ukr", tessdata=str(data))
            with pymupdf.open(stream=pdf, filetype="pdf") as doc:
                return doc[0].get_text()
    import pytesseract

    available = pytesseract.get_languages()
    langs = "+".join(l for l in ("eng", "rus", "ukr") if l in available)
    if not langs:
        raise ValueError("OCR requires Tesseract with eng, rus or ukr language data")
    return pytesseract.image_to_string(image, lang=langs, timeout=90)


def extract(path, password=""):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        import pymupdf
        from PIL import Image

        with pymupdf.open(path) as doc:
            if doc.needs_pass and not doc.authenticate(password):
                raise PasswordRequired(path.name)
            for i, page in enumerate(doc, 1):
                text = page.get_text(sort=True)
                if not text.strip() and page.get_images():
                    pix = page.get_pixmap(
                        dpi=180, colorspace=pymupdf.csRGB, alpha=False
                    )
                    text = ocr(
                        Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    )
                yield f"p. {i}", text
    elif ext == ".docx":
        from docx import Document

        doc = Document(path)
        parts = [p.text for p in doc.paragraphs]
        parts.extend(
            "\t".join(c.text for c in row.cells)
            for table in doc.tables
            for row in table.rows
        )
        yield "DOCX", "\n".join(parts)
    elif ext == ".pptx":
        from pptx import Presentation

        for i, slide in enumerate(Presentation(path).slides, 1):
            items = [s.text for s in slide.shapes if s.has_text_frame]
            items.extend(
                "\t".join(c.text for c in row.cells)
                for s in slide.shapes
                if s.has_table
                for row in s.table.rows
            )
            yield f"slide {i}", "\n".join(items)
    elif ext == ".xlsx":
        import openpyxl

        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book:
                yield (
                    sheet.title,
                    "\n".join(
                        "\t".join(str(c or "") if c != 0 else "0" for c in row)
                        for row in sheet.values
                    ),
                )
        finally:
            book.close()
    elif ext in (".jpg", ".png", ".jpeg"):
        from PIL import Image

        with Image.open(path) as image:
            yield "image", ocr(image)
    elif ext in (".csv", ".txt", ".md"):
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode(
                "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "cp1251"
            )
        if ext == ".csv":
            try:
                dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel
            text = "\n".join(
                "\t".join(row) for row in csv.reader(io.StringIO(text), dialect)
            )
        yield "text", text
    else:
        raise ValueError("Unsupported file type")


def chunks(text, limit=1200):
    buf = ""
    for paragraph in text.splitlines():
        line = paragraph.strip()
        if not line:
            continue
        if len(buf) + len(line) >= limit and buf:
            yield buf
            buf = ""
        while len(line) > limit:
            cut = line.rfind(" ", 0, limit) or limit
            if cut < 1:
                cut = limit
            yield line[:cut]
            line = line[cut:].lstrip()
        buf = (buf + "\n" + line).strip()
    if buf:
        yield buf


def derive(pages):
    qa, terms = [], []
    for ref, text in pages:
        question = heading = ""
        page_lang = "uk" if re.search("[іїєґІЇЄҐ]", text) else "ru"
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            pair = re.fullmatch(
                r"(?:\d{1,3}[.)]?\s+|[•]\s*)([A-Za-z][A-Za-z ()'/,\-]{1,70}?)\s{2,}([А-Яа-яІіЇїЄєҐґ][^\t]{0,110})",
                line,
            )
            if pair and not re.search(r"[_.]{2,}|\s{5,}\S", pair[2]):
                term = re.sub(r"^(?:a|an|the)\s+", "", pair[1].strip(), flags=re.I)
                other = pair[2].strip()
                if idx + 1 < len(lines):
                    continuation = lines[idx + 1].strip()
                    if re.fullmatch(
                        r"[а-яіїєґ][а-яіїєґА-ЯІЇЄҐ’' ,;()–-]{1,70}", continuation
                    ):
                        other += " " + continuation
                other = " ".join(other.split()).rstrip(",;")
                terms.append(
                    (
                        term,
                        other if page_lang == "ru" else "",
                        other if page_lang == "uk" else "",
                        "",
                        "",
                        "",
                    )
                )
                continue
            if "\t" in line:
                cols = [c.strip() for c in line.split("\t")]
                if (
                    len(cols) >= 3
                    and language(cols[0]) == "en"
                    and all(re.search("[А-Яа-яІіЇїЄє]", c) for c in cols[1:3])
                ):
                    terms.append(
                        (
                            cols[0],
                            cols[1],
                            cols[2],
                            cols[3] if len(cols) > 3 else "",
                            "",
                            "",
                        )
                    )
                    continue
                if (
                    len(cols) == 2
                    and language(cols[0]) == "en"
                    and re.match(r"^[А-Яа-яІіЇїЄєҐґ]", cols[1])
                ):
                    other_lang = "uk" if page_lang == "uk" else language(cols[1])
                    terms.append(
                        (
                            cols[0],
                            cols[1] if other_lang == "ru" else "",
                            cols[1] if other_lang == "uk" else "",
                            "",
                            "",
                            "",
                        )
                    )
                    continue
                if (
                    len(cols) == 2
                    and cols[0].endswith("?")
                    and cols[1]
                    and not cols[1].endswith("?")
                ):
                    qa.append((cols[0], cols[1], language(cols[1]), ref))
                    continue
            if line.endswith("?") or re.match(
                r"^(?:Q|Question|Вопрос|Питання)\s*:", line, re.I
            ):
                question = re.sub(
                    r"^(?:Q|Question|Вопрос|Питання)\s*:\s*", "", line, flags=re.I
                )
            elif question:
                labeled = re.match(
                    r"^(?:A|Answer|Ответ|Відповідь)\s*:\s*(.+)", line, re.I
                )
                if labeled:
                    answer = labeled[1]
                    qa.append((question, answer, language(answer), ref))
                question = ""
            elif line.startswith("#"):
                heading = line.strip("# ").strip()
            else:
                definition = re.match(
                    r"^([A-Z][A-Za-z -]{1,48}?) (?:is|are) (?:an? |the |used (?:to|for) )",
                    line,
                )
                subject = heading or (definition[1] if definition else "")
                if not heading and (
                    re.match(r"^(?:It|This|That|They|These|Those|There)\b", subject)
                    or re.search(r"\b(?:and|or)\b", subject)
                    and idx
                    and re.search(r"[A-Za-z,]$", lines[idx - 1].rstrip())
                ):
                    continue
                if (
                    subject
                    and len(subject.split()) <= 7
                    and not re.search(r"[?_]|\.{3}|\s{3,}\S", line)
                ):
                    subject = re.sub(r"^(?:A|An|The) ", "", subject, flags=re.I)
                    sentence = line
                    for continuation in lines[idx + 1 : idx + 5]:
                        if (
                            re.search(r"[.!?](?:\s|$)", sentence)
                            or not continuation.strip()
                        ):
                            break
                        tail = continuation.strip()
                        if re.search(r"[_?]|\s{4,}\S", tail) or re.match(
                            r"^(?:Task |Part |[\d•])", tail
                        ):
                            break
                        sentence += " " + tail
                    match = re.match(r"^(.{12,460}?[.!])(?:\s|$)", sentence)
                    if match and not re.search(r"\s{2,}|\bNOTE\b|_{2,}", match[1]):
                        answer = match[1]
                        for form in ("What is {}?", "Что такое {}?", "Що таке {}?"):
                            qa.append(
                                (form.format(subject), answer, language(answer), ref)
                            )
                    heading = ""
    return list(dict.fromkeys(qa)), list(dict.fromkeys(terms))
