"""Registry integrity and real MuJoCo model loading tests."""

from robot_descriptions._descriptions import DESCRIPTIONS

from robobench.registry import ARMS, HANDS, MODULES, load_arm, load_hand


def test_all_registered_descriptions_exist_in_robot_descriptions():
    for arm in ARMS.values():
        assert arm.description_name in DESCRIPTIONS, f"Missing arm: {arm.description_name}"
        assert DESCRIPTIONS[arm.description_name].has_mjcf
    for hand in HANDS.values():
        assert hand.description_name in DESCRIPTIONS, f"Missing hand: {hand.description_name}"
        assert DESCRIPTIONS[hand.description_name].has_mjcf
    for mod in MODULES.values():
        assert mod.description_name in DESCRIPTIONS, f"Missing module: {mod.description_name}"
        assert DESCRIPTIONS[mod.description_name].has_mjcf


def test_load_real_arm_and_hand():
    panda = load_arm("panda")
    assert panda.model.nq > 0
    assert len(panda.arm_actuator_ids) == 7

    allegro = load_hand("allegro_hand")
    assert allegro.model.nu >= 16
