import unittest
import pandas as pd
from check_output import validate

class Checks(unittest.TestCase):
    def test_rates(self):
        t = pd.DataFrame(dict(campaign=range(1,11),deliveries=10,view_rate=.6,completion=.5,
                              view_then_done=.3,purchase_after=.4))
        validate(t)
        for bad in (t.iloc[1:],t.assign(view_then_done=.9),t.assign(view_rate=-1),t.assign(deliveries=0)):
            with self.assertRaises(ValueError):
                validate(bad)
