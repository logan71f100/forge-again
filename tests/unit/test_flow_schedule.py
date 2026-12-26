"""The Automatic scheduler must give usable sigmas for flow models (Flux, Chroma, SD 3.5)."""

import os
import sys
import unittest

import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from backend.modules.k_prediction import (
    Prediction,
    PredictionDiscreteFlow,
    PredictionFlux,
)
from k_diffusion.external import ForgeScheduleLinker


class AutomaticSchedule(unittest.TestCase):
    def test_flow_models(self):
        for predictor in (
            PredictionFlux(mu=1.15),
            PredictionFlux(mu=1.0),
            PredictionDiscreteFlow(shift=3.0),
        ):
            for steps in (1, 6, 20, 150):
                with self.subTest(predictor=type(predictor).__name__, steps=steps):
                    sigmas = ForgeScheduleLinker(predictor).get_sigmas(steps)
                    self.assertEqual(len(sigmas), steps + 1)
                    self.assertAlmostEqual(sigmas[0].item(), 1.0, places=4)
                    self.assertEqual(sigmas[-1].item(), 0.0)
                    # a repeated value makes the samplers divide by zero
                    self.assertTrue((sigmas.diff() < 0).all())

    def test_sd_models_unchanged(self):
        predictor = Prediction(prediction_type="epsilon")
        expected = predictor.sigma(torch.linspace(999, 0, 20))
        sigmas = ForgeScheduleLinker(predictor).get_sigmas(20)
        self.assertTrue(torch.equal(sigmas[:-1], expected))
        self.assertEqual(sigmas[-1].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
