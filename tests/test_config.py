import dataclasses

import pytest
from serde import toml

from emevo import birth_and_death as bd
from emevo import genetic_ops as gops
from emevo.environments.registry import make
from emevo.exp_utils import BDConfig, CfConfig, GopsConfig


def test_bdconfig() -> None:
    with open("config/bd/20230530-a035-e020.toml") as f:
        bdconfig = toml.from_toml(BDConfig, f.read())

    birth_fn, hazard_fn = bdconfig.load_models()
    assert isinstance(birth_fn, bd.EnergyLogisticBirth)
    assert isinstance(hazard_fn, bd.ELGompertzHazard)


def test_cfconfig() -> None:
    with open("config/env/20231214-square.toml") as f:
        cfconfig = toml.from_toml(CfConfig, f.read())

    assert cfconfig.sensor_range == "wide"


def test_gopsconfig() -> None:
    with open("config/gops/20240112-mutation-0401-clipped.toml") as f:
        gopsconfig = toml.from_toml(GopsConfig, f.read())

    mutation = gopsconfig.load_model()
    assert isinstance(mutation, gops.BernoulliMixtureMutation)
    assert mutation.mutation_prob == 0.4
    assert isinstance(mutation.mutator, gops.UniformMutation)
    assert mutation.mutator.min_noise == -0.1
    assert mutation.mutator.max_noise == 0.1
    assert mutation.mutator.clip_min == -1
    assert mutation.mutator.clip_max == 1


@pytest.mark.parametrize("version", range(6))
@pytest.mark.parametrize("custom", [False, True])
def test_cfconfig_physics(version: int, custom: bool) -> None:
    config_text = (
        """
bias_factor = 0.35
viscous_damping = 0.75
allowed_penetration = 0.02
"""
        if custom
        else ""
    )
    if version in (1, 5):
        # Toxin and sodium environments need a second food source.
        config_text += "\nn_food_sources = 2\n"
        config_text += 'food_num_fn = ["constant", "constant"]\n'
        config_text += 'food_loc_fn = ["uniform", "uniform"]\n'
        config_text += "food_color = [[27, 121, 35, 255], [233, 82, 122, 255]]\n"
    config = toml.from_toml(CfConfig, config_text)
    env = make(f"CircleForaging-v{version}", **dataclasses.asdict(config))
    expected = (0.35, 0.75, 0.02) if custom else (0.2, 1.0, 0.005)
    assert env._physics.bias_factor == expected[0]
    assert env._physics.viscous_damping == expected[1]
    assert env._physics.allowed_penetration == expected[2]
