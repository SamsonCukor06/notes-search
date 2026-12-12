"""Unit tests that need no notes, no model download and no API key.

    python -m unittest discover tests
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sympy as sp

from vctutor import config, evaluate, ingest, mathtools, render, search
from vctutor.build_eval import load_questions
from vctutor.answer import answer, extract_final
from vctutor.tools import run_tool


class TestMathCleanup(unittest.TestCase):
    def test_cmex_letters_become_symbols(self):
        self.assertEqual(ingest._fix_span("ZZ", "CMEX10"), "∫∫")
        self.assertEqual(ingest._fix_span("I", "CMEX10"), "∮")
        self.assertEqual(ingest._fix_span("Z", "CMR12"), "Z")  # normal text is untouched

    def test_stretchy_bracket_codes(self):
        self.assertEqual(ingest._fix_span("\x12\x13", "CMEX10"), "()")

    def test_file_names(self):
        doc_id, title, chapter, sections, kind = ingest.parse_name(Path("13.2.2 - Line Integrals (Lecture 34).pdf"))
        self.assertEqual((doc_id, title, chapter, sections, kind),
                         ("13.2.2", "Line Integrals (Lecture 34)", "13", ["13.2"], "lecture"))
        doc_id, _, _, sections, kind = ingest.parse_name(
            Path("12.1.1 & 12.2.1 - Definite Integral of Two Variable Functions (Slide Deck AI).pdf"))
        self.assertEqual((doc_id, sections, kind), ("12.1.1 & 12.2.1", ["12.1", "12.2"], "slide-deck notes"))
        self.assertEqual(ingest.parse_name(Path("9.5.2. - Planes.pdf"))[0], "9.5.2")
        self.assertEqual(ingest.parse_name(Path("Exam 1 Review (Lecture 14).pdf"))[0], "review-L14")

    def test_other_file_names(self):
        doc_id, title, _, sections, _ = ingest.parse_name(
            Path("Topic 1.3 - First-Order Linear Equations (Integrating Factor) - 2026-10-22.pdf"))
        self.assertEqual((doc_id, title, sections), ("1.3", "First-Order Linear Equations (Integrating Factor)", ["1.3"]))
        doc_id, title, _, sections, kind = ingest.parse_name(Path("Week 4 notes.pdf"))
        self.assertEqual((doc_id, title, sections, kind), ("week-4-notes", "Week 4 notes", [], "notes"))


def _line(page, text, level=0, y=100.0):
    return ingest.Line(page, text, (72.0, y, 500.0, y + 12), level)


class TestChunkersAndUnits(unittest.TestCase):
    def setUp(self):
        lines = [
            _line(1, "1. Line Integrals", level=2, y=80),
            *[_line(1, "word " * 10, y=100 + 14 * i) for i in range(12)],
            _line(1, "Example 2: Work", level=2, y=300),
            _line(1, "Step 1: Parametrize", level=1, y=320),
            *[_line(1, "step " * 10, y=340 + 14 * i) for i in range(6)],
            _line(2, "Step 2: Integrate", level=1, y=80),
            *[_line(2, "green " * 10, y=100 + 14 * i) for i in range(50)],
        ]
        self.doc = ingest.Doc("13.2.2", "Line Integrals", "13", ["13.2"], "lecture", "x.pdf", lines, 2)
        self.units, self.line_unit = ingest.build_units(self.doc)

    def test_units_keep_a_worked_example_together(self):
        self.assertEqual([u["heading"] for u in self.units], ["1. Line Integrals", "Example 2: Work"])
        example = self.units[1]
        self.assertIn("Step 1: Parametrize", example["text"])
        self.assertIn("Step 2: Integrate", example["text"])  # bold step labels don't split a unit
        self.assertEqual([r["page"] for r in example["regions"]], [1, 2])

    def test_fixed_windows_point_to_units(self):
        chunks = ingest.chunk_doc(self.doc, self.units, self.line_unit, words_per_chunk=100, overlap=20)
        self.assertTrue(all(len(c["text"].split()) <= 100 for c in chunks))
        self.assertEqual(chunks[0]["chunk_id"], "13.2.2:c01")
        self.assertEqual(chunks[0]["unit_id"], "13.2.2:u01")
        self.assertEqual(chunks[-1]["unit_id"], "13.2.2:u02")

    def test_section_chunks_split_at_labels_but_map_to_the_example(self):
        chunks = ingest.chunk_doc_sections(self.doc, self.units, self.line_unit)
        step2 = [c for c in chunks if "Step 2" in c.get("heading", "")]
        self.assertTrue(step2)
        self.assertTrue(all(c["unit_id"] == "13.2.2:u02" for c in step2))  # expands back to the full example
        self.assertTrue(all(len(c["text"].split()) <= 300 + 10 for c in chunks))
        self.assertTrue(any("(continued)" in c["text"] for c in chunks))

    def test_notes_without_headings_split_by_page(self):
        lines = [_line(pg, "plain text " * 20, y=100 + 20 * i) for pg in (1, 2, 3) for i in range(15)]
        doc = ingest.Doc("week-1", "Week 1", "", [], "notes", "w.pdf", lines, 3)
        units, _ = ingest.build_units(doc)
        self.assertEqual([u["page_start"] for u in units], [1, 2, 3])  # one long section -> one per page

    def test_running_headers_are_dropped(self):
        lines = [_line(1, "Lecture 36 (3/30)", y=760), _line(2, "Lecture 36 (3/30)", y=760),
                 _line(1, "real text", y=400), _line(2, "Only once", y=760)]
        kept = [ln.text for ln in ingest.drop_running_headers(lines, page_height=792)]
        self.assertEqual(kept, ["real text", "Only once"])

    def test_build_indexes_fixed_chunks_with_live_progress(self):
        import tempfile
        from unittest import mock

        import numpy as np

        from vctutor import config, search

        class FakeEmbedder:
            def encode(self, texts, **_):
                return np.ones((len(texts), 384), dtype=np.float32)

        msgs = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(config, "COLLECTIONS_DIR", Path(tmp)), \
                mock.patch.object(search, "embedder", return_value=FakeEmbedder()), \
                mock.patch.object(search, "EMBED_BATCH", 2):
            ingest.build_collection("t", "Test", "general", [self.doc], [],
                                    progress=lambda f, m: msgs.append((f, m)))
            n_fixed = len(search.load_chunks("fixed", "t"))
            self.assertEqual(len(np.load(config.embeddings_path("fixed", "t"))), n_fixed)
            self.assertFalse(search.has_embeddings("section", "t"))  # indexed the first time it's used
            search.clear_caches()
        indexing = [(f, m) for f, m in msgs if m.startswith("Indexing for search")]
        self.assertGreater(len(indexing), 2)  # the bar moves during the slow step
        self.assertIn(f"{n_fixed} of {n_fixed} pieces", indexing[-1][1])
        fractions = [f for f, _ in msgs]
        self.assertEqual(fractions, sorted(fractions))

    def test_expand_to_units_merges_hits(self):
        from unittest import mock
        from vctutor import search

        units = {u["unit_id"]: u for u in self.units}
        hits = [{"chunk_id": "a", "unit_id": "13.2.2:u02", "unit_offset": 0, "score": 1},
                {"chunk_id": "b", "unit_id": "13.2.2:u02", "unit_offset": 50, "score": 0.9},
                {"chunk_id": "c", "unit_id": "13.2.2:u01", "unit_offset": 0, "score": 0.8}]
        with mock.patch.object(search, "load_units", return_value=units):
            out = search.expand_to_units(hits, max_words=10_000)
        self.assertEqual([u["unit_id"] for u in out], ["13.2.2:u02", "13.2.2:u01"])
        self.assertEqual(out[0]["matched"], ["a", "b"])
        self.assertIn("Step 1: Parametrize", out[0]["context_text"])


class TestMathtools(unittest.TestCase):
    def test_helpers(self):
        x, y, z, t = mathtools.x, mathtools.y, mathtools.z, mathtools.t
        self.assertEqual(list(mathtools.curl(mathtools.vec(x**2 * y, y * z, x * z**2))), [-y, -z**2, -x**2])
        self.assertEqual(mathtools.line_integral(mathtools.vec(y, x), mathtools.vec(t, t**2), t, 0, 1, (x, y)), 1)
        self.assertEqual(mathtools.potential(mathtools.vec(2 * x * y + 1, x**2 + 3 * y**2), (x, y)), x**2 * y + x + y**3)

    def test_grading(self):
        cases = [
            ("2pi", "2*pi", "value", True),
            ("\\frac{3\\pi}{2}", "3*pi/2", "value", True),
            ("<-y, -z^2, -x^2>", "vec(-y, -z**2, -x**2)", "vector", True),
            ("6x + 3y + 2z = 6", "6*x + 3*y + 2*z - 6", "equation", True),
            ("x^2 y + x + y^3 + 7", "x**2*y + x + y**3", "potential", True),
            ("4.98", "Rational(249, 50)", "value", True),
            ("13", "12", "value", False),
            ("(1, 2)", "vec(1, 2, 0)", "vector", False),
            ("", "1", "value", False),
        ]
        for got, expected, kind, ok in cases:
            with self.subTest(got=got):
                self.assertEqual(mathtools.grade(got or None, expected, kind)[0], ok)

    def test_unsafe_input_is_rejected(self):
        for bad in ["__import__('os').system('ls')", "().__class__", "open('x')", "lambda: 1"]:
            with self.subTest(bad=bad):
                with self.assertRaises(mathtools.UnsafeExpression):
                    mathtools.evaluate(bad)
        self.assertFalse(mathtools.grade("__import__('os')", "1", "value")[0])

    def test_answer_key_matches(self):
        questions = json.loads((Path(__file__).parent.parent / "eval" / "questions.json").read_text())
        for q in (q for q in questions if q["type"] == "computation"):
            with self.subTest(id=q["id"]):
                self.assertTrue(mathtools.equivalent(mathtools.evaluate(q["answer"]), mathtools.evaluate(q["solution"]), q["kind"]))


class TestSearchHelpers(unittest.TestCase):
    def test_normalize_query(self):
        from vctutor.search import normalize_query

        q = normalize_query("∫_C F · dr, F = ⟨e^(x−1), xy⟩, r(t) = ⟨t⁴, t³⟩, 0 ≤ t ≤ 2")
        self.assertEqual(q, "integral _C F dr, F = <e^(x-1), xy>, r(t) = <t^4, t^3>, 0 <= t <= 2")
        self.assertEqual(normalize_query("∇×F and ∇·F"), "curl F and divergence F")
        self.assertEqual(normalize_query("y″ + 3y′"), "y'' + 3y'")
        self.assertEqual(normalize_query("A⁻¹ and Aᵀ, x ∈ ℝ³"), "A inverse and A transpose , x in R ^3")
        self.assertIn("laplace transform", normalize_query("ℒ{t²}"))

    def test_keyboards_are_well_formed(self):
        from vctutor.mathbox import KEYBOARDS

        for kb in KEYBOARDS.values():
            for _, keys in kb["groups"]:
                for label, insert, back, tip in keys:
                    self.assertTrue(label and insert and tip)
                    self.assertTrue(0 <= back < len(insert) or back == 0)

    def test_collection_slugs(self):
        from vctutor import config

        self.assertEqual(config.slugify("Differential Equations!"), "differential-equations")
        self.assertEqual(config.slugify("  "), "notes")

    def test_rrf_rewards_agreement(self):
        from vctutor.search import rrf

        a = [(1, 0.9), (2, 0.8), (3, 0.7)]
        b = [(2, 9.0), (4, 8.0), (1, 7.0)]
        self.assertEqual([i for i, _ in rrf([a, b], k=4)], [2, 1, 4, 3])


class TestMethodLabels(unittest.TestCase):
    def test_matching_units(self):
        from vctutor.labels import matching_units

        units = {
            "13.3.2:u04": {"doc_id": "13.3.2", "heading": "Part 2: The Parametric Method"},
            "13.3.2:u05": {"doc_id": "13.3.2", "heading": "Parametric Examples"},
            "13.4.2:u03": {"doc_id": "13.4.2", "heading": "Parametric Method (The Last Resort)"},
            "12.8.2:u02": {"doc_id": "12.8.2", "heading": "Cylindrical Coordinates"},
            "12.8.2:u03": {"doc_id": "12.8.2", "heading": "Triple Integrals in Cylindrical Coordinates"},
            "13.4.1:u03": {"doc_id": "13.4.1", "heading": "2. Applying Green’s Theorem"},
        }
        self.assertEqual(matching_units(["13.3.2", "parametric method"], units), ["13.3.2:u04"])  # same doc only
        self.assertEqual(matching_units(["12.8.2", "Cylindrical Coordinates"], units), ["12.8.2:u02", "12.8.2:u03"])
        self.assertEqual(matching_units(["12.8.2", "=Cylindrical Coordinates"], units), ["12.8.2:u02"])
        self.assertEqual(matching_units(["13.4.1", "Applying Green's"], units), ["13.4.1:u03"])  # curly quote


class TestToolAndLoop(unittest.TestCase):
    def test_run_tool(self):
        self.assertEqual(run_tool("sympy", {"expression": "integrate(x*y**2, (x, 0, 2), (y, 0, 3))"}), ("18", False))
        out, is_error = run_tool("sympy", {"expression": "__import__('os')"})
        self.assertTrue(is_error)
        self.assertTrue(run_tool("nope", {})[1])

    def test_extract_final(self):
        self.assertEqual(extract_final("work...\nFINAL: (4, 4)\n"), "(4, 4)")
        self.assertEqual(extract_final("**FINAL:** `2*pi`"), "2*pi")
        self.assertIsNone(extract_final("no final line"))

    def test_tool_loop_with_fake_server(self):
        import anthropic
        import httpx2 as httpx

        sent = []

        def handler(request):
            body = json.loads(request.content)
            sent.append(body)
            if len(sent) == 1:
                content = [{"type": "thinking", "thinking": "", "signature": "s"},
                           {"type": "tool_use", "id": "toolu_1", "name": "sympy",
                            "input": {"expression": "curl(vec(x*y, y*z, z*x))"}}]
                stop = "tool_use"
            else:
                content = [{"type": "text", "text": "Done [13.5a.1:c06]\nFINAL: (-y, -z, -x)"}]
                stop = "end_turn"
            return httpx.Response(200, json={
                "id": f"msg_{len(sent)}", "type": "message", "role": "assistant", "model": body["model"],
                "content": content, "stop_reason": stop, "stop_sequence": None, "stop_details": None,
                "usage": {"input_tokens": 10, "output_tokens": 5}})

        client = anthropic.Anthropic(api_key="fake", http_client=anthropic.DefaultHttpxClient(
            transport=httpx.MockTransport(handler)))
        r = answer("curl of <xy, yz, zx>?", method="none", use_tools=True, final_line=True, client=client)
        self.assertEqual(r["final"], "(-y, -z, -x)")
        self.assertEqual(r["tool_calls"][0]["output"], "(-y, -z, -x)")
        self.assertEqual([m["role"] for m in sent[1]["messages"]], ["user", "assistant", "user"])
        self.assertEqual(sent[1]["messages"][1]["content"][0]["type"], "thinking")  # thinking passed back
        self.assertNotIn("temperature", sent[0])

    def test_method_first_rewrite(self):
        import anthropic
        import httpx2 as httpx

        from vctutor import rewrite

        sent = []

        def handler(request):
            body = json.loads(request.content)
            sent.append(body)
            text = json.dumps({"method": "parametrize the curve and integrate F(r(t)) . r'(t) dt",
                               "search_query": "parametric method line integral F(r(t)) r'(t) dt"})
            return httpx.Response(200, json={
                "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "stop_sequence": None, "stop_details": None, "usage": {"input_tokens": 50, "output_tokens": 20}})

        client = anthropic.Anthropic(api_key="fake", http_client=anthropic.DefaultHttpxClient(
            transport=httpx.MockTransport(handler)))
        out = rewrite.rewrite_query("Evaluate the line integral of <y, x> along r(t) = <t, t^2>.",
                                    client=client, use_cache=False)
        self.assertIn("parametrize", out["method"])
        self.assertEqual(sent[0]["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(sent[0]["output_config"]["effort"], "low")


class TestSampleNotes(unittest.TestCase):
    """End to end on the PDFs in sample_notes/: read them, build sections and chunks in a
    temporary folder, and search them with BM25 (so no embedding model is downloaded)."""

    SLUG = "sample-notes"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.patcher = mock.patch.object(config, "COLLECTIONS_DIR", Path(cls.tmp.name))
        cls.patcher.start()
        search.clear_caches()
        root = config.ROOT / "sample_notes"
        docs, skipped = ingest.load_pdfs([p for p, _ in ingest.find_pdfs_in(root)], root)
        cls.info = ingest.build_collection(cls.SLUG, "Sample Notes", "vector-calculus", docs, skipped,
                                           source=str(root), chunkings=())  # () = skip the embeddings
        cls.questions = load_questions(config.ROOT / "eval" / "sample_questions.json")

    @classmethod
    def tearDownClass(cls):
        cls.patcher.stop()
        search.clear_caches()
        cls.tmp.cleanup()

    def test_every_note_is_read_and_split_into_sections(self):
        self.assertEqual((self.info["n_docs"], self.info["skipped"]), (8, 0))
        units = search.load_units(self.SLUG)
        self.assertGreaterEqual(len(units), 25)
        headings = " | ".join(u["heading"] for u in units.values())
        self.assertIn("2. The parametric method", headings)
        self.assertIn("Example: finding a potential function", headings)

    def test_integral_signs_survive_extraction(self):
        text = " ".join(c["text"] for c in search.load_chunks("fixed", self.SLUG) if c["doc_id"] == "3.1")
        self.assertIn("∫", text)  # LaTeX's big-operator font comes out of the PDF as the letter Z
        self.assertNotIn("ZZ", text)

    def test_keyword_search_finds_the_right_note(self):
        for query, doc in [("second derivative test saddle point", "2.2"),
                           ("switch to polar coordinates over a disk", "3.1"),
                           ("paddle wheel in a fluid", "4.2"),
                           ("plane through three points", "1.2")]:
            hits = search.search(query, method="bm25", k=3, collection=self.SLUG)
            self.assertEqual(hits[0]["doc_id"], doc, query)

    def test_hits_widen_to_whole_sections_with_page_regions(self):
        hits = search.search("find a potential function", method="bm25", k=3, collection=self.SLUG)
        units = search.expand_to_units(hits, collection=self.SLUG)
        self.assertTrue(units and units[0]["matched"])
        region = units[0]["regions"][0]
        png = render.render_region(render.unit_pdf(units[0]), region["page"], region["bbox"], dpi=72)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")

    def test_sample_questions_are_scored(self):
        sections = {s for u in search.load_units(self.SLUG).values() for s in u["sections"]}
        for q in self.questions:
            self.assertTrue(set(q["expected_sections"]) <= sections, q["id"])
        res = evaluate.retrieval_experiment(self.questions, collection=self.SLUG, methods=("bm25",))
        for (chunking, method), ranks in res["rows"].items():
            m = evaluate._metrics(ranks)
            self.assertEqual(m["n"], len(self.questions))
            self.assertGreaterEqual(m["recall@5"], 0.9, f"{chunking}/{method}")
        self.assertEqual(res["method_ids"], [])  # method labels belong to the private notes only

    def test_empty_group_has_zero_metrics(self):
        self.assertEqual(evaluate._metrics([])["recall@5"], 0.0)


class TestReviewFixes(unittest.TestCase):
    """Regression tests for problems found in the December 2026 code review."""

    def test_expression_cannot_build_strings_to_escape(self):
        # digits, dots and parentheses can spell any string: (95).to_bytes().decode() is "_"
        payload = "+".join(f"({ord(c)}).to_bytes().decode()" for c in "__import__('os').getpid()")
        for text in (f"simplify({payload})", "(95).to_bytes()", "x.free_symbols", "pi.evalf", "integrate.__name__"):
            with self.subTest(text=text[:30]):
                with self.assertRaises(mathtools.UnsafeExpression):
                    mathtools.evaluate(text)
        out, is_error = run_tool("sympy", {"expression": f"simplify({payload})"})
        self.assertTrue(is_error)
        self.assertIn("UnsafeExpression", out)
        # the grader reads Claude's FINAL line with SymPy's parser: no attribute access there either
        ok, note = mathtools.grade("(95).p.to_bytes().decode()", "2", "value")
        self.assertEqual((ok, note), (False, "couldn't parse: UnsafeExpression"))

    def test_allowed_expressions_still_work(self):
        self.assertEqual(mathtools.to_text(mathtools.evaluate("gradient(x**2*y, (x, y)).subs([(x, 1), (y, 2)])")), "(4, 1)")
        self.assertEqual(mathtools.evaluate("integrate(x*y**2, (x, 0, 2), (y, 0, 3))"), 18)
        self.assertEqual(mathtools.evaluate("vec(1, 2, 3)[0] + cross(vec(1, 0, 0), vec(0, 1, 0))[2]"), 2)
        self.assertEqual(mathtools.grade("2pi", "2*pi", "value"), (True, ""))
        self.assertEqual(mathtools.grade("<4, 4>", "vec(4, 4)", "vector"), (True, ""))

    def test_several_solutions_are_not_flattened(self):
        text = mathtools.to_text(mathtools.evaluate("solve([x**2 - 1, y - x], [x, y])"))
        self.assertEqual(text, "[(-1, -1), (1, 1)]")

    def test_absolute_value_is_not_graded_as_equal(self):
        self.assertFalse(mathtools.equivalent(sp.Abs(mathtools.x), mathtools.x, "expression"))
        self.assertTrue(mathtools.equivalent(mathtools.x * 2, mathtools.x + mathtools.x, "expression"))

    def test_final_line(self):
        self.assertEqual(extract_final("work\nFINAL: 2*pi"), "2*pi")
        self.assertEqual(extract_final("**FINAL:** 2*pi"), "2*pi")
        self.assertEqual(extract_final("**FINAL: 2*pi**"), "2*pi")
        self.assertIsNone(extract_final("FINALLY we get 3"))

    def test_spaced_nabla_means_curl_and_divergence(self):
        self.assertIn("curl", search.normalize_query("Compute ∇ × F for F = ⟨y, x⟩"))
        self.assertIn("divergence", search.normalize_query("Find ∇ · F"))
        self.assertIn("divergence", search.normalize_query("∇⋅F"))
        self.assertIn("gradient", search.normalize_query("∇f at (1, 2)"))

    def test_file_names_without_a_section_number(self):
        for name, doc_id, title in [("lecture-01.pdf", "lecture-01", "lecture-01"),
                                    ("week-3-notes.pdf", "week-3-notes", "week-3-notes"),
                                    ("2024-01-15 lecture.pdf", "2024-01-15-lecture", "2024-01-15 lecture"),
                                    ("Lecture 01 - Intro.pdf", "lecture-01-intro", "Lecture 01 - Intro")]:
            got = ingest.parse_name(Path(name))
            self.assertEqual((got[0], got[1]), (doc_id, title), name)
        self.assertEqual(ingest.parse_name(Path("13.5a - Curl (Lecture 40).pdf"))[:2], ("13.5a", "Curl (Lecture 40)"))

    def test_uppercase_pdf_and_empty_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = next((config.ROOT / "sample_notes").glob("1.1*.pdf"))
            (Path(tmp) / "SCAN0001.PDF").write_bytes(src.read_bytes())
            self.assertEqual([p.name for p, _ in ingest.find_pdfs_in(Path(tmp))], ["SCAN0001.PDF"])
        with mock.patch("sys.argv", ["ingest", "--dir", "/no/such/folder/for-notes-search"]):
            with self.assertRaises(SystemExit) as cm:
                ingest.main()
        self.assertIn("Folder not found", str(cm.exception))

    def test_keyword_search_returns_nothing_for_no_match(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(config, "COLLECTIONS_DIR", Path(tmp)):
            search.clear_caches()
            root = config.ROOT / "sample_notes"
            docs, skipped = ingest.load_pdfs([p for p, _ in ingest.find_pdfs_in(root)][:2], root)
            ingest.build_collection("two-notes", "Two Notes", "general", docs, skipped, chunkings=())
            self.assertEqual(search.search("zzqx qqzv", method="bm25", collection="two-notes"), [])
            self.assertTrue(search.search("dot product angle", method="bm25", collection="two-notes"))
            # a line separator inside note text must not break loading the index
            path = config.units_path("two-notes")
            first = json.loads(path.read_text(encoding="utf-8").split("\n")[0])
            first["text"] = "line one\u2028line two"
            path.write_text(json.dumps(first, ensure_ascii=False) + "\n", encoding="utf-8")
            search.clear_caches()
            self.assertEqual(len(search.load_units("two-notes")), 1)
        search.clear_caches()

    def test_heading_less_vectors_use_their_own_file(self):
        with mock.patch.object(config, "CONTEXT_HEADERS", False):
            self.assertEqual(config.embeddings_path("fixed", "x").name, "embeddings_no_headers.npy")
        self.assertEqual(config.embeddings_path("fixed", "x").name, "embeddings.npy")


if __name__ == "__main__":
    unittest.main()
