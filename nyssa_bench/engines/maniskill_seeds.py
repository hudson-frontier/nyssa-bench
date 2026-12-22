from __future__ import annotations

from collections.abc import Iterable
from operator import index


MANISKILL_SEED_MAPPING = "nyssa-maniskill-uint32-v1"
MANISKILL_SEED_SPACE = 2**32


def maniskill_simulator_seed(episode_seed: int) -> int:
    """Map a logical episode identity into ManiSkill's NumPy seed space."""
    if isinstance(episode_seed, bool):
        raise ValueError("ManiSkill episode seed must be a non-negative integer")
    try:
        episode_seed = index(episode_seed)
    except TypeError as exc:
        raise ValueError("ManiSkill episode seed must be a non-negative integer") from exc
    if episode_seed < 0:
        raise ValueError("ManiSkill episode seed must be a non-negative integer")
    return episode_seed % MANISKILL_SEED_SPACE


def validate_maniskill_seed_schedule(
    episode_seeds: Iterable[int], *, training_episode_seeds: Iterable[int] = (),
    redact_seeds: bool = False,
) -> None:
    """Reject aliased identities, allowing paired reuse of the same episode."""
    training = {maniskill_simulator_seed(seed) for seed in training_episode_seeds}
    owners: dict[int, int] = {}
    for episode_seed in episode_seeds:
        simulator_seed = maniskill_simulator_seed(episode_seed)
        owner = owners.setdefault(simulator_seed, episode_seed)
        if owner != episode_seed:
            if redact_seeds:
                raise ValueError("ManiSkill simulator seed collision in the evaluation schedule")
            raise ValueError(
                f"ManiSkill simulator seed collision: episodes {owner} and "
                f"{episode_seed} both map to {simulator_seed}"
            )
        if simulator_seed in training:
            if redact_seeds:
                raise ValueError("ManiSkill evaluation seed overlaps the training seed schedule")
            raise ValueError(
                f"ManiSkill simulator seed {simulator_seed} for evaluation episode "
                f"{episode_seed} overlaps the training seed schedule"
            )
