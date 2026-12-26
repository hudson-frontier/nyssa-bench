"""Run a configured OpenVLA adapter on the three ManiSkill smoke tasks.

Set NYSSA_OPENVLA_POLICY to a local module:factory or file.py:factory.
The factory supplies the model, observation preprocessing and action transform.
"""

from nyssa_bench import PolicyRunner, Suite
from nyssa_bench.policies.openvla_adapter import OpenVLAPolicy


def main() -> None:
    policy = OpenVLAPolicy()
    suite = Suite.load("maniskill_smoke_v0")
    runner = PolicyRunner(policy=policy, engine="maniskill", episodes=5, out="runs/openvla_example")
    runner.evaluate(suite)


if __name__ == "__main__":
    main()
