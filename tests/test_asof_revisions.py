from datetime import datetime, timedelta, timezone
from unittest import TestCase

from pinneapple_systems.time_series.asof import known_revisions


class TestAvailability(TestCase):
    def test_invariance(self):
        t = datetime(2025, 1, 1, tzinfo=timezone.utc)
        day = timedelta(days=1)
        current = dict(key="a", published_at=t, received_at=t)
        newer = dict(current, published_at=t + day, received_at=t + day)
        late = dict(current, published_at=t - day, received_at=t + day)
        rows = [newer, current, late]
        self.assertEqual(known_revisions(rows, t), {"a": current})
        newer["amount"] = 1e9
        self.assertEqual(known_revisions(reversed(rows), t), {"a": current})
        self.assertEqual(known_revisions(rows, t + day), {"a": newer})
        self.assertEqual(known_revisions([late], t), {})
        with self.assertRaises(ValueError):
            known_revisions([current, current], t)
        for timestamp in (None, datetime(2025, 1, 1)):
            with self.assertRaises(ValueError):
                known_revisions([dict(current, received_at=timestamp)], t)
