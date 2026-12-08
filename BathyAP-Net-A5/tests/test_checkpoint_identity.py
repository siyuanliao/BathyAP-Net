import unittest

from bathyap_net_a5.model import MODEL_ARCHITECTURE, PREVIOUS_MODEL_ARCHITECTURE, LEGACY_MODEL_ARCHITECTURE, checkpoint_matches, TRAIN_OBJECTIVE


class CheckpointIdentityTests(unittest.TestCase):
    def test_current_and_legacy_identity(self):
        for name in (MODEL_ARCHITECTURE, PREVIOUS_MODEL_ARCHITECTURE, LEGACY_MODEL_ARCHITECTURE):
            state = {"model_name": name, "training_objective": TRAIN_OBJECTIVE}
            self.assertTrue(checkpoint_matches(state))

    def test_reject_other_variants(self):
        self.assertFalse(checkpoint_matches({"model_name": "BathyAP-Net"}))
        self.assertFalse(checkpoint_matches({"model_name": "MAP-Net", "training_objective": TRAIN_OBJECTIVE}))
        self.assertFalse(checkpoint_matches({"model_name": "BathyAP-Net", "training_objective": TRAIN_OBJECTIVE}))
        self.assertFalse(checkpoint_matches({"model_name": "MAP-Net-A1", "training_objective": TRAIN_OBJECTIVE}))
        self.assertFalse(checkpoint_matches({"model_name": "BathyAP-Net-A1", "training_objective": TRAIN_OBJECTIVE}))

    def test_reject_missing_objective(self):
        self.assertFalse(checkpoint_matches({"model_name": LEGACY_MODEL_ARCHITECTURE}))
