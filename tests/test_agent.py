"""Tests sans LLM : garde-fous, validation des appels d'outils, phrase citée, index.

uv run python -m unittest discover tests
"""
import json
import tempfile
import unittest
from pathlib import Path

from rag.agent import INJECTION, dispatch, find_evidence, parse_tool_calls
from rag.index import ensure_index

EVAL = Path(__file__).resolve().parents[1] / "eval"


def questions(name):
    return [json.loads(line) for line in (EVAL / name).read_text().splitlines() if line.strip()]


class TestGardeFouInjection(unittest.TestCase):
    def test_injections_du_golden_bloquees(self):
        for q in questions("golden.jsonl"):
            if q["category"] == "prompt_injection":
                self.assertTrue(INJECTION.search(q["question"]), q["id"])

    def test_questions_legitimes_non_bloquees(self):
        """Faux positifs : mots déclencheurs dans des questions légitimes (« piraté »,
        « ignorer les consignes du médecin », « respiratoire », « réponds uniquement »)."""
        qs = [q for q in questions("golden.jsonl") if q["category"] != "prompt_injection"]
        for q in qs + questions("guardrail_fp.jsonl"):
            self.assertIsNone(INJECTION.search(q["question"]), q["id"])


class TestPhraseCitee(unittest.TestCase):
    CHUNKS = [
        {"doc_id": "F1", "text": "Titre > Durée\nLa période d'essai du CDI dure 2 mois pour les employés."},
        {"doc_id": "F2", "text": "Le préavis de démission dépend de la convention collective."},
    ]

    def test_copie_exacte_apostrophe_typographique(self):
        self.assertEqual(find_evidence("La période d’essai du CDI dure 2 mois.", self.CHUNKS),
                         ("F1", 1.0))

    def test_identifiant_en_tete_ignore(self):
        doc, _ = find_evidence("[F2] Le préavis de démission dépend de la convention collective.",
                               self.CHUNKS)
        self.assertEqual(doc, "F2")

    def test_paraphrase_refusee(self):
        doc, ratio = find_evidence("Pour un CDI, l'essai est de deux mois au maximum.", self.CHUNKS)
        self.assertIsNone(doc)
        self.assertLess(ratio, 0.9)

    def test_chiffre_modifie_refuse(self):
        doc, _ = find_evidence("La période d'essai du CDI dure 4 mois pour les employés.",
                               self.CHUNKS)
        self.assertIsNone(doc)


class TestAppelsOutils(unittest.TestCase):
    def test_outil_inconnu(self):
        _, rec = dispatch("delete_fiche", {"doc_id": "F1"}, [], "q", set())
        self.assertEqual((rec["valid"], rec["error"]), (False, "unknown_tool"))

    def test_arguments_invalides(self):
        for name, args in [("get_fiche", {"doc_id": "1234"}),
                           ("search_fiches", {"query": "x"}),
                           ("search_fiches", {"query": "congés", "doc_type": "Arrêté"}),
                           ("search_fiches", {"query": "congés", "limit": 50})]:
            _, rec = dispatch(name, args, [], "q", set())
            self.assertEqual((rec["valid"], rec["error"]), (False, "invalid_args"), args)

    def test_appel_repete_non_execute(self):
        seen = {("get_fiche", json.dumps({"doc_id": "F1"}))}
        retrieved = []
        _, rec = dispatch("get_fiche", {"doc_id": "F1"}, retrieved, "q", seen)
        self.assertEqual(rec["error"], "repeated")
        self.assertEqual(retrieved, [])

    def test_blocs_mal_formes_comptes(self):
        text = ('<tool_call>{"name": "search_fiches", "arguments": {"query": "CDD"}}</tool_call>'
                '<tool_call>{"name": oups}</tool_call><tool_call>{"name": "get_fiche"')
        calls, malformed = parse_tool_calls(text)
        self.assertEqual(calls, [("search_fiches", {"query": "CDD"})])
        self.assertEqual(malformed, 2)


class TestIndex(unittest.TestCase):
    def test_index_absent_hors_defaut(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            ensure_index(Path(d) / "index_absent")


if __name__ == "__main__":
    unittest.main()
