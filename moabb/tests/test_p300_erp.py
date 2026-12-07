"""Public names for the P300 paradigm."""

import unittest

from moabb.paradigms import ERP, P300
from moabb.paradigms.p300 import ERP as module_erp


class TestERPAlias(unittest.TestCase):
    def test_erp_names_p300(self):
        self.assertIs(ERP, P300)
        self.assertIs(module_erp, P300)
        self.assertEqual(ERP().events, ["Target", "NonTarget"])
