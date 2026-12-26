import unittest
import ollamavault


class TestOllamaVault(unittest.TestCase):
    def test_rank_chunks_prefers_relevant(self):
        chunks = [
            {"source": "a.md", "text": "Docker compose setup for Caddy reverse proxy", "tokens": ollamavault.tokenize("Docker compose setup for Caddy reverse proxy")},
            {"source": "b.md", "text": "Grocery shopping list apples and milk", "tokens": ollamavault.tokenize("Grocery shopping list apples and milk")},
        ]
        top = ollamavault.rank_chunks("How do I configure Caddy Docker?", chunks, top_k=1)
        self.assertEqual(len(top), 1)
        self.assertEqual(top[0]["source"], "a.md")


if __name__ == "__main__":
    unittest.main()
