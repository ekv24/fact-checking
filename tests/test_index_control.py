import unittest
from evals.index_control import compare


class IndexControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_document_omitted_from_index(self):
        result = await compare()
        shown, hidden = result["visible"], result["invisible"]
        self.assertEqual(shown["page_at_direct_url"],hidden["page_at_direct_url"])
        self.assertEqual(shown["baseline"],"supports")
        self.assertEqual(hidden["baseline"],"insufficient_data")
        self.assertTrue(hidden["signal"])
        self.assertEqual(hidden["counterfactual"],"refutes")
        self.assertEqual(hidden["searches"],3)
