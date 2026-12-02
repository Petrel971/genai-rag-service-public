"""Tests du chunking : uv run python -m unittest discover tests"""
import unittest

from rag.index import MAX_CHARS, chunk_doc, tokenize

DOC = {
    "doc_id": "F0", "title": "Titre", "url": "u", "type": "Fiche pratique",
    "sections": [
        {"path": ["CDI"], "text": "Phrase courte."},
        {"path": ["CDI"], "text": "Autre phrase."},
        {"path": ["CDD"], "text": "Règle du CDD."},
        {"path": ["Long"], "text": " ".join(["Une phrase assez longue pour remplir."] * 80)},
    ],
}


class TestChunking(unittest.TestCase):
    def setUp(self):
        self.chunks = chunk_doc(DOC)

    def test_fusion_meme_chemin(self):
        cdi = [c for c in self.chunks if c["path"] == ["CDI"]]
        self.assertEqual(len(cdi), 1)
        self.assertIn("Autre phrase.", cdi[0]["text"])

    def test_pas_de_melange_de_chemins(self):
        for c in self.chunks:
            self.assertFalse("CDD" in c["path"] and "Phrase courte." in c["text"])

    def test_prefixe_titre_et_chemin(self):
        self.assertTrue(all(c["text"].startswith("Titre > ") for c in self.chunks))

    def test_section_longue_coupee(self):
        long = [c for c in self.chunks if c["path"] == ["Long"]]
        self.assertGreater(len(long), 1)
        self.assertTrue(all(len(c["text"]) < MAX_CHARS + 300 for c in long))

    def test_ids_uniques(self):
        ids = [c["chunk_id"] for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_tokenize_sans_accents_ni_mots_vides(self):
        self.assertEqual(tokenize("Le préavis de la démission"), ["preavis", "demission"])


if __name__ == "__main__":
    unittest.main()
