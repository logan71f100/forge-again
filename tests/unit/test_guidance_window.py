"""Stop CFG at: where in a run CFG and the negative prompt are switched off."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'packages_3rdparty')]

from backend.misc.guidance_window import cfg_has_ended, run_progress

# 8 steps the way k-diffusion hands them over: 9 levels, the last one zero
SIGMAS = [1.0, 0.95, 0.89, 0.81, 0.7, 0.55, 0.36, 0.15, 0.0]


class CfgEnd(unittest.TestCase):
    def test_off_by_default(self):
        for sigma in SIGMAS[:-1]:
            self.assertFalse(cfg_has_ended(None, SIGMAS, sigma))
            self.assertFalse(cfg_has_ended(1.0, SIGMAS, sigma))

    def test_half_way_leaves_the_first_half_alone(self):
        ended = [cfg_has_ended(0.5, SIGMAS, sigma) for sigma in SIGMAS[:-1]]
        self.assertEqual(ended, [False] * 4 + [True] * 4)


if __name__ == '__main__':
    unittest.main()
