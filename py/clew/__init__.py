"""Clew: an AlphaZero-style Arimaa engine, trained by self-play from zero.

The rules, search and self-play are Rust (``clew._core``); the network and
training are PyTorch (``clew.model``, ``clew.train``).
"""

from ._core import (  # noqa: F401
    Arena,
    Engine,
    MOVE_PLANES,
    NUM_ACTIONS,
    NUM_PLANES,
    NUM_PLANES_SINGLE,
    FEATURE_PLANES,
    POLICY_PLANES,
    SelfPlay,
    describe_action,
    encode_states,
    probe_targets,
    legal_mask,
    concept_labels,
    mirror_table,
)
