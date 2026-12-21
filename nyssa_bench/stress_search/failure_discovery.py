"""Collect first failure witnesses, then replay them on fresh simulation seeds."""

from copy import deepcopy

from nyssa_bench.stress_search import (
    StressObservation,
    StressProposal,
    make_stress_sampler,
)


def _labels(obs):
    if obs.status != "policy_failure":
        return set()
    return {
        (e["role"], e["category"], e["subtype"])
        for e in obs.failure_events
        if e["role"] not in {"contributing_condition", "candidate_cause"}
    }


def discover(
    space,
    run,
    *,
    study_seed,
    budget,
    replay_seeds,
    max_witnesses,
    sampler="boundary_adaptive",
    config=None,
):
    seeds = tuple(replay_seeds)
    if (
        any(type(x) is not int or x < 1 for x in (budget, max_witnesses))
        or type(study_seed) is not int
        or study_seed < 0
    ):
        raise ValueError("invalid discovery limits")
    if (
        not seeds
        or any(type(x) is not int or x < 0 for x in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("distinct replay seeds required")
    search = make_stress_sampler(
        sampler, space, study_seed=study_seed, budget=budget, config=config
    )
    trials = []
    used = set()

    def observe(p):
        space.stressor_config(p)
        result = run(deepcopy(p))
        if (
            not isinstance(result, StressObservation)
            or result.proposal_id != p.proposal_id
        ):
            raise ValueError("unmatched observation")
        obs = StressObservation.from_dict(deepcopy(result.to_dict()))
        trials.append({"proposal": p.to_dict(), "observation": obs.to_dict()})
        return obs

    witnesses = {}
    while len(search.proposals) < budget:
        proposals = search.propose(1)
        if not proposals:
            break
        p = proposals[0]
        if p.discovery_seed in used or p.discovery_seed in seeds:
            raise ValueError("seed overlap")
        used.add(p.discovery_seed)
        obs = observe(p)
        search.update([obs])
        for label in sorted(_labels(obs)):
            witnesses.setdefault(label, p)
    selected = {}
    for p in witnesses.values():
        if p.proposal_id in selected:
            continue
        if len(selected) >= max_witnesses:
            break
        selected[p.proposal_id] = p
    checks = {}
    for parent in selected.values():
        replay = []
        for seed in seeds:
            p = StressProposal(
                f"replay-{parent.proposal_id}-{seed}",
                len(trials),
                deepcopy(parent.point),
                seed,
                phase="confirmation",
                parent_proposal_ids=(parent.proposal_id,),
            )
            replay.append(observe(p))
        checks[parent.proposal_id] = replay
    archive = []
    for label, parent in witnesses.items():
        rows = checks.get(parent.proposal_id, [])
        valid = [o for o in rows if o.status in ("success", "policy_failure")]
        hits = sum(label in _labels(o) for o in valid)
        archive.append(
            {
                "signature": list(label),
                "witness": parent.proposal_id,
                "attempted": len(rows),
                "valid": len(valid),
                "hits": hits,
                "recurrence": hits / len(valid) if valid else None,
                "complete": len(valid) == len(seeds),
            }
        )
    return {
        "format": "nyssa-discovery-v1",
        "space_sha256": space.sha256,
        "study_seed": study_seed,
        "sampler": sampler,
        "config": search.config,
        "budget": budget,
        "max_witnesses": max_witnesses,
        "replay_seeds": list(seeds),
        "discovery_stop": search.stopping_reason or "budget_exhausted",
        "archive": archive,
        "trials": trials,
    }
