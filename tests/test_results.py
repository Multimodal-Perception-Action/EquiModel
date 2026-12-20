import unittest

from results.summarize import ablation_table, main_table, paired_table, read_placements


class PaperTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_placements()

    def test_table_one(self):
        expected = {
            "nadeau": (762, 6.196, 9.920, 799, 791),
            "li": (816, 4.067, 7.433, 849, 831),
            "wingender": (667, 28.852, 114.305, 840, 839),
            "baktash_resting": (812, 7.506, 11.258, 821, 820),
            "anyplace": (641, 30.801, 123.496, 879, 879),
            "equimodel": (900, 0.134, 0.070, 900, 900),
        }
        table = main_table(self.data)
        rounded = {
            k: (done, round(f, 3), round(m, 3), nf, nm) for k, (done, f, m, nf, nm) in table.items()
        }
        self.assertEqual(rounded, expected)

    def test_table_two(self):
        measured, completed, pairs = paired_table(self.data)
        self.assertEqual((measured, completed), (644, 335))
        self.assertEqual(
            pairs,
            {
                "nadeau": (499, 615, 497, 254),
                "li": (568, 603, 555, 290),
                "wingender": (640, 644, 640, 331),
                "baktash_resting": (456, 610, 454, 232),
                "anyplace": (624, 644, 624, 324),
            },
        )

    def test_table_three(self):
        expected = {
            "equimodel": (900, 0.134, 0.896, 0.070, 0.797),
            "no_contact_model": (900, 1.596, 53.788, 1.937, 31.891),
            "diagonal_response": (900, 0.131, 0.896, 0.070, 3.002),
            "one_shot": (900, 1.438, 50.666, 1.894, 32.106),
        }
        rows = ablation_table(self.data)
        self.assertEqual({k: tuple(round(v, 3) for v in row) for k, row in rows.items()}, expected)
