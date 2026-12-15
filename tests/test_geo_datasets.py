import unittest

from tabbiomed.data.curation import geo_datasets


class GeoDatasetRules(unittest.TestCase):
    def test_uc_remission_requires_moderate_to_severe_disease(self):
        for pucai, route, remission, expected in (
            ("15", "CS-Oral", "No", None),
            ("30", "CS-IV", "Yes", None),
            ("35", "CS-Oral", "No", (0, "0|CS-Oral")),
            ("65", "CS-IV", "Yes", (1, "1|CS-IV")),
            ("35", "5ASA", "No", None),
        ):
            with self.subTest(pucai=pucai, route=route):
                characteristics = {
                    "diagnosis": "Ulcerative Colitis",
                    "initial treatment": route,
                    "pucai": pucai,
                    "week 4 remission": remission,
                }
                result = geo_datasets.uc_remission({"characteristics": characteristics})
                self.assertEqual(result, expected)

    def test_graft_loss_at_five_years(self):
        for loss, days, expected in (
            ("0", "1826", None),
            ("0", "1826.25", (0, "0|V1")),
            ("0", "2100", (0, "0|V1")),
            ("1", "180", (1, "1|V1")),
            ("1", "1826.25", (1, "1|V1")),
            ("1", "1827", (0, "0|V1")),
        ):
            with self.subTest(loss=loss, days=days):
                characteristics = {
                    "set": "V1",
                    "death censored graft loss": loss,
                    "follow up days": days,
                }
                result = geo_datasets.graft_loss({"characteristics": characteristics})
                self.assertEqual(result, expected)
