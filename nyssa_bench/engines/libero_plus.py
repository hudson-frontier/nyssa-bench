"""Paired evaluation for two explicit LIBERO-Plus cases."""

import hashlib
from dataclasses import dataclass

import numpy as np

BASE = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
)
CASES = {
    "native": BASE,
    "view": BASE + "_view_11_15_100_0_0_initstate_0",
    "language": BASE + "_language_1_view_0_0_100_0_0_initstate_0",
}


@dataclass(frozen=True)
class Trial:
    condition: str
    seed: int
    state: str
    image: str
    prompt: str
    success: bool
    steps: int
    replay: str | None = None


def capture(condition, seed, policy, *, record=None):
    """Run in the corresponding isolated installation. Supply a fresh policy per call."""
    from nyssa_bench.engines.libero_spatial import (
        SpatialEngine,
        open_native,
        spatial_task,
    )

    case = CASES[condition]

    def opener(name, index):
        env, state, prompt = open_native(name, index)
        # The Plus filename includes the camera settings. Keep the language fixed.
        return env, state, BASE.replace("_", " ") if condition == "view" else prompt

    engine = SpatialEngine(opener)
    try:
        task = spatial_task(variant=case if condition != "native" else None)
        engine.load_task(task)
        obs, info = engine.reset(seed)
        prompt = obs["instruction"]
        image = hashlib.sha256(obs["agentview_image"].tobytes()).hexdigest()
        if hasattr(policy, "reset"):
            policy.reset(task=task, seed=seed)
        if record:
            record(engine.render())
        for step in range(1, 221):
            obs, _, done, cut, out = engine.step(policy.act(obs))
            if record:
                record(engine.render())
            if done or cut:
                return Trial(
                    condition,
                    info["seed"],
                    info["state_sha256"],
                    image,
                    prompt,
                    out["success"],
                    step,
                )
        raise RuntimeError("missing episode boundary")
    finally:
        engine.close()


def paired_report(clean, shifted, condition):
    if condition not in ("view", "language"):
        raise ValueError("unknown shift")

    def index(rows, expected):
        result = {}
        for row in rows:
            if (
                row.condition != expected
                or type(row.seed) is not int
                or row.seed < 0
                or row.seed in result
                or type(row.success) is not bool
                or type(row.steps) is not int
                or not 1 <= row.steps <= 220
                or not all(
                    isinstance(v, str) and v.strip()
                    for v in (row.state, row.image, row.prompt)
                )
            ):
                raise ValueError("invalid or duplicate trial")
            result[row.seed] = row
        return result

    baseline = index(clean, "native")
    changed = index(shifted, condition)
    if not baseline or baseline.keys() != changed.keys():
        raise ValueError("unmatched seeds")
    pairs = []
    unsupported = []
    for seed, x in sorted(baseline.items()):
        y = changed[seed]
        if x.state != y.state:
            raise ValueError("unmatched initial states")
        if (x.image != y.image, x.prompt != y.prompt) != (
            condition == "view",
            condition == "language",
        ):
            unsupported.append(seed)
            continue
        pairs.append(
            {
                "seed": seed,
                "delta": int(y.success) - int(x.success),
                "failure_step": None if y.success else y.steps,
                "prompts": [x.prompt, y.prompt],
                "replays": [x.replay, y.replay],
            }
        )
    delta = np.asarray([pair["delta"] for pair in pairs])
    interval = None
    if len(delta) > 1:
        rng = np.random.default_rng(0)
        means = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
        interval = np.quantile(means, [0.025, 0.975]).tolist()
    return {
        "case": CASES[condition],
        "pairs": pairs,
        "unsupported": unsupported,
        "success_delta": float(delta.mean()) if len(delta) else None,
        "bootstrap95": interval,
    }
