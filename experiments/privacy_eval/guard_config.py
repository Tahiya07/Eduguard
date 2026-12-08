"""Select which PrivacyGuard configuration is active during an evaluation.

The deployed application loads ``models/federated_privacy_guard.json`` lazily and silently
falls back to the regex/lexical rules when it is absent. The published evaluation ran with a
trained federated model present. ``federated_model`` switches between the two so both
configurations can be measured on the same inputs.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from privacy import privacy_guard  # noqa: E402
from privacy.federated_privacy import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FederatedPrivacyConfig,
    FederatedPrivacyGuardModel,
    train_federated_privacy_guard,
)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
REPRO_MODEL_PATH = ARTIFACT_DIR / "federated_privacy_guard_repro.json"


def deployed_model_present() -> bool:
    return (ROOT / DEFAULT_MODEL_PATH).is_file()


def reproduce_evaluated_model(force: bool = False) -> FederatedPrivacyGuardModel:
    """Retrain the federated guard with the defaults of privacy/train_federated_privacy_guard.py.

    Training is seeded (seed 42), so this reproduces the configuration behind the reported
    evaluation. It is written under experiments/, never to models/.
    """
    if REPRO_MODEL_PATH.is_file() and not force:
        return FederatedPrivacyGuardModel.load(REPRO_MODEL_PATH)
    from privacy.train_federated_privacy_guard import build_training_examples

    config = FederatedPrivacyConfig(rounds=30, local_epochs=4, learning_rate=0.18, clip_norm=2.5,
                                    dp_noise=0.2, dp_delta=1e-5, threshold=0.62, n_features=2048)
    model, _ = train_federated_privacy_guard(build_training_examples(), config)
    REPRO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(REPRO_MODEL_PATH)
    return model


@contextlib.contextmanager
def federated_model(model: FederatedPrivacyGuardModel | None):
    """Run privacy_guard with ``model`` as its federated component (None = rules only)."""
    saved = (privacy_guard._FEDERATED_MODEL, privacy_guard._FEDERATED_MODEL_LOADED)
    privacy_guard._FEDERATED_MODEL, privacy_guard._FEDERATED_MODEL_LOADED = model, True
    try:
        yield
    finally:
        privacy_guard._FEDERATED_MODEL, privacy_guard._FEDERATED_MODEL_LOADED = saved
