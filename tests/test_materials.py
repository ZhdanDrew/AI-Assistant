import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from pptx import Presentation
from openpyxl import Workbook
from app import documents
from app.config import Settings
from app.knowledge import Library
from app.language import parse
from app.models import locate


class MaterialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_office(self):
        word = Document()
        word.add_heading("Pilot transfer")
        word.add_paragraph("A ladder connects the pilot boat to the ship.")
        word.save(self.root / "a.docx")
        self.assertIn(
            "Pilot transfer", list(documents.extract(self.root / "a.docx"))[0][1]
        )
        slides = Presentation()
        slide = slides.slides.add_slide(slides.slide_layouts[1])
        slide.shapes.title.text = "Navigation"
        slides.save(self.root / "a.pptx")
        self.assertIn(
            ("slide 1", "Navigation\n"), list(documents.extract(self.root / "a.pptx"))
        )
        book = Workbook()
        book.active.append(["anchor", "якорь", "якір"])
        book.save(self.root / "a.xlsx")
        self.assertIn(
            "anchor\tякорь\tякір", list(documents.extract(self.root / "a.xlsx"))[0][1]
        )

    def test_pdf_password_and_source(self):
        with pymupdf.open() as doc:
            doc.new_page().insert_text((40, 60), "The anchor is on deck.")
            doc.save(
                self.root / "p.pdf",
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="fixture-owner",
                user_pw="read",
            )
        with self.assertRaises(documents.PasswordRequired):
            list(documents.extract(self.root / "p.pdf"))
        ref, text = list(documents.extract(self.root / "p.pdf", "read"))[0]
        self.assertEqual(ref, "p. 1")
        self.assertIn("anchor", text)

    def test_actual_ocr_on_png_and_pdf(self):
        img = Image.new("RGB", (900, 150), "white")
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 44)
        ImageDraw.Draw(img).text(
            (30, 40), "Pilot ladder inspection", fill="black", font=font
        )
        img.save(self.root / "scan.png")
        self.assertIn(
            "ladder", list(documents.extract(self.root / "scan.png"))[0][1].lower()
        )
        with pymupdf.open() as doc:
            page = doc.new_page(width=450, height=75)
            page.insert_image(page.rect, filename=str(self.root / "scan.png"))
            doc.save(self.root / "scan.pdf")
        self.assertIn(
            "ladder", list(documents.extract(self.root / "scan.pdf"))[0][1].lower()
        )

    def test_index_update_delete_archive(self):
        k = Library(self.root / "db")
        self.addCleanup(k.db.close)
        f = self.root / "exam.md"
        f.write_text(
            "Q: Where is the pilot station?\nA: The pilot station is east of the harbour.\n",
            encoding="utf-8",
        )
        key = k.ingest(f)
        self.assertEqual(k.ingest(f), key)
        q = "Where is the pilot station?"
        self.assertEqual(
            k.instant(q, parse(q, Settings()))[0],
            "The pilot station is east of the harbour.",
        )
        f.write_text(
            "Q: Where is the pilot station?\nA: It is north of the harbour.",
            encoding="utf-8",
        )
        k.ingest(f)
        self.assertIn("north", k.instant(q, parse(q, Settings()))[0])
        archive = self.root / "backup.json"
        k.export(archive)
        self.assertNotIn(str(self.root), archive.read_text("utf-8"))
        k.change("DELETE FROM docs WHERE id=?", (key,))
        self.assertFalse(k.search(q))
        k.restore(archive)
        n = len(k.rows("SELECT id FROM docs"))
        k.restore(archive)
        self.assertEqual(n, len(k.rows("SELECT id FROM docs")))
        self.assertIn("north", k.instant(q, parse(q, Settings()))[0])

    @unittest.skipUnless(locate("multilingual-e5-small"), "install multilingual E5")
    def test_cross_language_semantics(self):
        k = Library(":memory:")
        self.addCleanup(k.db.close)
        for name, text in [
            ("weather", "Dense fog reduces visibility at sea."),
            ("loading", "The cargo plan shows where containers are stowed."),
            ("people", "Спасательный жилет удерживает человека на плаву."),
        ]:
            k.index(name, name, "", [("p. 1", text)])
        for q, expected in [
            ("Що допомагає людині триматися на воді?", "people"),
            ("How can a person stay afloat in the water?", "people"),
            ("Как туман влияет на видимость?", "weather"),
        ]:
            self.assertEqual(k.search(q)[0]["name"], expected)

    def test_csv_quiz_and_bilingual_glossary(self):
        path = self.root / "words.csv"
        path.write_text("word,ru,uk\nquay,причал,причал\n", encoding="utf-8")
        text = list(documents.extract(path))[0][1]
        self.assertIn("quay\tпричал\tпричал", text)
        qa, terms = documents.derive([("1", text + "\nWhat is a ship?\tA vessel.")])
        self.assertEqual(terms[0][:3], ("quay", "причал", "причал"))
        self.assertTrue(qa)

    def test_exam_questions_and_parallel_translations(self):
        page = "What is the sea state?\nTask 2. Look at the next picture.\nWhat is your call sign?\tЯкий ваш позивний?\n1. quantitative data    кількісні дані"
        qa, terms = documents.derive([("p. 1", page)])
        self.assertEqual(qa, [])
        self.assertEqual(
            terms[0][:3], ("What is your call sign?", "", "Який ваш позивний?")
        )
        self.assertEqual(terms[1][:3], ("quantitative data", "", "кількісні дані"))

    def test_partial_glossary_preserves_existing_languages(self):
        k = Library(":memory:")
        self.addCleanup(k.db.close)
        k.save_term(("mast", "мачта", "", "", "", ""))
        k.save_term(("mast", "", "щогла", "", "", ""))
        for q, translated in [
            ("Как переводится mast?", "Мачта"),
            ("Як перекладається mast?", "Щогла"),
        ]:
            self.assertEqual(k.instant(q, parse(q, Settings()))[0], translated)
