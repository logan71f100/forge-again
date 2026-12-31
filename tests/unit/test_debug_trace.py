"""--debug run tracing: what it records, and that it stays out of the way when off."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'packages_3rdparty')]

from backend.misc import debug_trace


class Tracing(unittest.TestCase):
    def setUp(self):
        self.was = debug_trace.enabled
        debug_trace.events.clear()
        del debug_trace.open_spans[:]

    def tearDown(self):
        debug_trace.enabled = self.was
        debug_trace.events.clear()
        del debug_trace.open_spans[:]

    def test_off_records_nothing(self):
        debug_trace.enabled = False
        with debug_trace.span('pass', batch=1) as record:
            debug_trace.add(skipped=True)
            debug_trace.count('sent_ahead_mb', 5)
        debug_trace.note('anything')
        self.assertIsNone(record)
        self.assertEqual(debug_trace.events, [])


class Summary(unittest.TestCase):
    def passes(self, seconds, shared, skipped=()):
        return [dict(t=i, kind='pass', batch=1, seconds=s, skipped=i in skipped, mem=dict(dedicated_mb=10000, shared_mb=m))
                for i, (s, m) in enumerate(zip(seconds, shared))]

    def test_names_the_slow_passes_and_the_overflow(self):
        trace = self.passes([7, 7, 7, 7, 25, 95], [150, 150, 150, 150, 400, 480])
        text = '\n'.join(debug_trace.summary(dict(size='1696x2048'), trace, 150.0))
        self.assertIn('SLOW PASSES', text)
        self.assertIn('pass 5, 6', text)
        self.assertIn('OVERFLOW: 330 MB', text)
        self.assertIn('first seen at pass 5', text)


if __name__ == '__main__':
    unittest.main()
