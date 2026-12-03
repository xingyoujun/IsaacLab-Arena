# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Each G2-Eval environment builds from the locked pack, draws stable layouts, and judges a successful end a success.

Needs the locked pack (``python -m isaaclab_arena.g2_eval.pack download``, or ``G2_EVAL_ASSETS_DIR``).
"""

import json
import os
from pathlib import Path

import pytest

from isaaclab_arena.g2_eval import pack
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

EPISODES = 3
SETTLE_STEPS = 30
SETTLED_M = 0.01
"""An object moves less than this while the drawn layout settles, and while the successful end settles."""
START_TILT_MAX_DEG = 10.0
END_SETTLE_STEPS = 150
"""Control steps (10 s) a successful end may take to come to rest and be judged a success."""


def _pack_present() -> bool:
    manifest = pack.pack_root() / "manifest.json"
    return manifest.is_file() and pack.digest(manifest) == pack.lock()["manifest_sha256"]


requires_pack = pytest.mark.skipif(not _pack_present(), reason="the locked G2-Eval pack is not downloaded")


def _tasks(schema: str) -> list[str]:
    """The locked tasks of a ``task.json`` schema."""
    if not _pack_present():
        return []
    root = pack.pack_root()
    return [
        n
        for n in pack.lock()["tasks"]
        if json.loads((root / "tasks" / n / "task.json").read_text())["schema"] == schema
    ]


V2_STEPS = 300
"""Zero-action control steps (20 s) of a v2 task's first episode: nothing moves, nothing succeeds or fails."""
LAYOUT_XY_M = 0.002
"""An object starts this close to its listed layout position (the start lifts it 1 mm; it settles in one step)."""
FIXED_YAW_DEG = 0.5
ARM_JOINTS = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)], [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
"""The right and left arm joints in action order."""
IMAGE_DIR_ENV = "G2_EVAL_TEST_IMAGE_DIR"
"""Where ``test_g2_eval_v2_head_camera`` saves each v2 task's head-camera frame (``g2eval_<task>_head.png``)."""


def _build(name: str, enable_cameras: bool = False, **overrides):
    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena_environments.cli import ensure_environments_registered

    ensure_environments_registered()
    factory = EnvironmentRegistry().get_component_by_name(name)
    description = factory().build(factory._legacy_argparse_cfg_type(enable_cameras=enable_cameras, **overrides))
    argv = ["--num_envs", "1", *(["--enable_cameras"] if enable_cameras else [])]
    args = get_isaaclab_arena_cli_parser().parse_args(argv)
    return ArenaEnvBuilder(description, arena_env_builder_cfg_from_argparse(args)).make_registered()


def _write_poses(base, poses: dict) -> None:
    """Write object poses T_W_O (task frame) into environment 0, at rest."""
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    import warp as wp

    origins = base.scene.env_origins
    origin = (wp.to_torch(origins) if isinstance(origins, wp.array) else origins)[0]
    index = torch.tensor([0], device=base.device)
    for obj, T in poses.items():
        T = np.asarray(T, float)
        pose = torch.tensor(
            np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()], dtype=torch.float32, device=base.device
        )
        pose[:3] += origin[:3].to(pose.dtype)
        base.scene[obj].write_root_pose_to_sim_index(root_pose=pose[None], env_ids=index)
        base.scene[obj].write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=base.device), env_ids=index
        )


def _pilot_holds(checks: list, arms) -> dict:
    """What the pilot's judgement saw each hand hold: arm -> object -> [object] (``Judge.update``'s ``grasped``)."""
    found = {arm: {} for arm in arms}
    for check in checks:
        if check.get("check") == "is_grasped" and check["holds"]:
            for hand in check["hands"]:
                found[hand][check["args"]["label"]] = [check["args"]["label"]]
        found_nested = _pilot_holds(check.get("of") or [], arms)
        for hand, objects in found_nested.items():
            found[hand].update(objects)
    return found


def _test_g2_eval_v2_environments(simulation_app, names):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    from isaaclab_arena.g2_eval import layout
    from isaaclab_arena.g2_eval.success_check import Judge
    from isaaclab_arena.g2_eval.task import (
        ee_poses,
        grasp_labels,
        grasped_objects,
        gripper_openings,
        judges,
        layout_pose,
        object_poses,
    )

    for name in names:
        loaded = pack.load_task(name)
        task = loaded["task"]
        objects = list(task["objects"])
        fixed = [obj for obj, spec in task["objects"].items() if spec["fixed"]]
        count = len(task["randomization"]["layouts"])
        lift = float(task["spawn_lift_m"])
        held = grasp_labels(task)
        env = _build(name)
        try:
            base = env.unwrapped
            zero = torch.zeros(env.action_space.shape, device=base.device)
            starts, taken = [], []
            for episode in range(EPISODES):
                env.reset()
                index = base._g2_eval_layouts[0]
                expected = layout.layout_index(0, base._g2_eval_episodes[0] - 1, 1, count)
                assert index == expected, f"{name}: episode starts from layout {index}, not {expected}"
                taken.append(index)
                env.step(zero)
                start = object_poses(base, objects)[0]
                for obj in objects:
                    position, quat = layout_pose(task, index, obj, lift)
                    xy = float(np.linalg.norm(start[obj][:2, 3] - position[:2]))
                    dz = float(start[obj][2, 3] - position[2])
                    assert (
                        xy < LAYOUT_XY_M and -0.003 < dz < 0.001
                    ), f"{name} {obj}: {xy:.4f} m, dz {dz:.4f} m off layout"
                    if obj in fixed:
                        turn = Rotation.from_matrix(start[obj][:3, :3]).inv() * Rotation.from_quat(quat)
                        assert np.degrees(turn.magnitude()) < FIXED_YAW_DEG, f"{name} {obj}: not at its layout turn"
                judge = judges(base, name)[0]["judge"]
                steps = V2_STEPS if episode == 0 else SETTLE_STEPS
                for _ in range(steps):
                    env.step(zero)
                    terms = {
                        t: bool(base.termination_manager.get_term(t)[0])
                        for t in ("success", "check_failed", "object_dropped")
                    }
                    assert not any(terms.values()), f"{name}: an idle episode ended: {terms} {judge.result()}"
                    if held:
                        hands = grasped_objects(base, held, gripper_openings(base, task["success_check"]["ee_bodies"]))
                        assert not any(hands[0].values()), f"{name}: idle open hands hold {hands[0]}"
                settled = object_poses(base, objects)[0]
                for obj in objects:
                    moved = float(np.linalg.norm(settled[obj][:3, 3] - start[obj][:3, 3]))
                    tipped = float(np.degrees(np.arccos(np.clip(settled[obj][:3, 2] @ start[obj][:3, 2], -1.0, 1.0))))
                    print(
                        f"{name} layout {index} {obj}: start {start[obj][:3, 3].round(4).tolist()}, moved {moved:.4f} m"
                    )
                    assert moved < SETTLED_M, f"{name}: {obj} moved {moved:.3f} m in {steps} idle steps"
                    assert tipped < START_TILT_MAX_DEG, f"{name}: {obj} tipped over by {tipped:.1f} deg"
                assert judge.outcome is None and judge.step == steps + 1, (name, judge.result())
                print(f"{name} layout {index}: judged {judge.step} steps, {judge.result()['segments']}")
                starts.append(np.r_[[start[obj][:2, 3] for obj in objects]])
            assert taken == [taken[0] + k for k in range(EPISODES)], f"{name}: layouts {taken} not taken in turn"
            assert all(not np.allclose(starts[0], other) for other in starts[1:]), f"{name}: layouts all the same"

            # The pilot's successful end (provenance.json), written into the simulation and left to settle on the
            # physics only; judged from the pilot's start with the robot as the sim holds it (arms home, grippers open).
            # An end held in a hand would fall from the robot at home: it is judged as the pilot ended, holding
            # what the pilot's judgement saw held.
            recorded = json.loads((loaded["root"] / "provenance.json").read_text())["success_check"]
            provenance = recorded["poses"]
            spec = task["success_check"]
            labels = [label for label, entry in spec["objects"].items() if not entry.get("pose")]
            grasped = None
            if held:
                end = {obj: np.asarray(provenance["end"][obj], float) for obj in labels}
                grasped = _pilot_holds(recorded["pilot"]["checks"], spec["ee_bodies"])
            else:
                _write_poses(base, provenance["end"])
                for _ in range(SETTLE_STEPS * base.cfg.decimation):
                    base.scene.write_data_to_sim()
                    base.sim.step(render=False)
                    base.scene.update(dt=base.physics_dt)
                end = object_poses(base, labels)[0]
            ends, openings = ee_poses(base, spec["ee_bodies"])[0], gripper_openings(base, spec["ee_bodies"])[0]
            initial = {obj: np.asarray(T, float) for obj, T in provenance["start"].items()}
            judge = Judge(spec)
            for _ in range(len(judge.segments) + 1):
                judge.update(end, ends, ends, initial, openings, grasped)
            for obj in labels:
                moved = float(np.linalg.norm(end[obj][:3, 3] - np.asarray(provenance["end"][obj])[:3, 3]))
                print(f"{name} {obj}: the pilot's end settled {moved:.4f} m")
            print(f"{name} pilot's end: {judge.result()}")
            assert judge.outcome == "success", f"{name}: the pilot's end is not a success: {judge.result()}"
        finally:
            env.close()
    return True


def _test_g2_eval_v2_head_camera(simulation_app, names, directory):
    import numpy as np
    import torch

    import warp as wp
    from PIL import Image

    for name in names:
        env = _build(name, enable_cameras=True)
        try:
            base = env.unwrapped
            env.reset()
            robot = base.scene["robot"]
            # Hold both arms where the reset put them (grippers open), as the training data start.
            q = wp.to_torch(robot.data.joint_pos)[0]
            arms = [[q[robot.joint_names.index(j)] for j in side] for side in ARM_JOINTS]
            one = torch.ones(1, device=base.device)
            hold = torch.cat([torch.stack(arms[0]), one, torch.stack(arms[1]), one])[None]
            for _ in range(3):
                env.step(hold)
            (camera,) = (key for key in base.scene.sensors if "head" in key)
            rgb = base.scene.sensors[camera].data.output["rgb"]
            rgb = (wp.to_torch(rgb) if isinstance(rgb, wp.array) else rgb)[0, ..., :3].detach().cpu().numpy()
            assert rgb.std() > 1.0, f"{name}: the head camera sees a blank image"
            path = Path(directory) / f"g2eval_{name}_head.png"
            Image.fromarray(rgb.astype(np.uint8)).save(path)
            print(f"{name}: head camera {rgb.shape} at layout {base._g2_eval_layouts[0]} -> {path}")
        finally:
            env.close()
    return True


def _test_g2_eval_environments(simulation_app, names=None):
    import json
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    import warp as wp

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.g2_eval.success import evaluate
    from isaaclab_arena.g2_eval.task import object_poses, object_states, relations_hold
    from isaaclab_arena_environments.cli import ensure_environments_registered

    ensure_environments_registered()
    arm_joints = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)], [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
    for name in names or _tasks(pack.TASK_SCHEMA):
        loaded = pack.load_task(name)
        task = loaded["task"]
        objects = list(task["objects"])
        randomization = task["randomization"]
        factory = EnvironmentRegistry().get_component_by_name(name)
        description = factory().build(factory._legacy_argparse_cfg_type())
        args = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", "1"])
        env = ArenaEnvBuilder(description, arena_env_builder_cfg_from_argparse(args)).make_registered()
        try:
            base = env.unwrapped
            robot = base.scene["robot"]

            def hold():
                """Joint-position action holding both arms where they are, grippers open."""
                q = wp.to_torch(robot.data.joint_pos)[0]
                right, left = ([q[robot.joint_names.index(j)] for j in side] for side in arm_joints)
                one = torch.ones(1, device=base.device)
                return torch.cat([torch.stack(right), one, torch.stack(left), one])[None]

            starts = []
            for _ in range(EPISODES):
                env.reset()
                start = object_poses(base, objects)[0]
                for obj, T in start.items():
                    rest = np.asarray(task["objects"][obj]["rest_pose"]["position_m"][:2])
                    reach = randomization.get("xy_m", 0.0)
                    assert np.all(np.abs(T[:2, 3] - rest) <= reach + 1e-4), (name, obj, T)
                for _ in range(SETTLE_STEPS):
                    env.step(hold())
                settled = object_poses(base, objects)[0]
                for obj in objects:
                    moved = float(np.linalg.norm(settled[obj][:3, 3] - start[obj][:3, 3]))
                    # Tipping is a turn away from how it started (it may rest tilted: an orange on its flat side).
                    tipped = float(np.degrees(np.arccos(np.clip(settled[obj][:3, 2] @ start[obj][:3, 2], -1.0, 1.0))))
                    print(f"{name} {obj}: start {start[obj][:3, 3].round(4).tolist()}, settled {moved:.4f} m")
                    assert moved < SETTLED_M, f"{name}: {obj} moved {moved:.3f} m while settling"
                    assert tipped < START_TILT_MAX_DEG, f"{name}: {obj} tipped over by {tipped:.1f} deg"
                assert not relations_hold(base, name)[0], f"{name} succeeds at its start"
                starts.append(np.r_[[start[obj][:2, 3] for obj in objects]])
            if randomization.get("mode") != "fixed":
                assert any(not np.allclose(starts[0], other) for other in starts[1:]), f"{name}: layouts all the same"

            # A successful end (the pack's provenance: the approved pilot's or a collected episode's last state, or one
            # constructed in the bins), written into the simulation and left to settle; the physics only, so that the
            # success termination does not reset the episode.
            provenance = json.loads((loaded["root"] / "provenance.json").read_text())
            origins = base.scene.env_origins
            origin = (wp.to_torch(origins) if isinstance(origins, wp.array) else origins)[0]
            index = torch.tensor([0], device=base.device)
            for obj, T in provenance["success_check"]["poses"]["end"].items():
                T = np.asarray(T, float)
                pose = torch.tensor(
                    np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()], dtype=torch.float32, device=base.device
                )
                pose[:3] += origin[:3].to(pose.dtype)
                base.scene[obj].write_root_pose_to_sim_index(root_pose=pose[None], env_ids=index)
                base.scene[obj].write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros((1, 6), device=base.device), env_ids=index
                )
            # Settle until the relations hold (an object put in a bin rocks to rest), at most END_SETTLE_STEPS.
            written, held_at = None, None
            for step in range(END_SETTLE_STEPS):
                for _ in range(base.cfg.decimation):
                    base.scene.write_data_to_sim()
                    base.sim.step(render=False)
                    base.scene.update(dt=base.physics_dt)
                if written is None:
                    written = object_poses(base, objects)[0]
                if bool(relations_hold(base, name)[0]):
                    held_at = step
                    break
            end = object_poses(base, objects)[0]
            judged = evaluate(task["success"], loaded["geometry"], end, object_states(base, task)[0])
            print(f"{name} successful end held after {held_at} control steps: {judged}")
            assert held_at is not None, f"{name}: the successful end is not a success: {judged}"
            for obj in objects:
                moved = float(np.linalg.norm(end[obj][:3, 3] - written[obj][:3, 3]))
                print(f"{name} {obj}: successful end settled {moved:.4f} m")
                assert moved < SETTLED_M, f"{name}: {obj} moved {moved:.3f} m from the successful end"
        finally:
            env.close()
    return True


@requires_pack
def test_g2_eval_environments():
    assert run_function_with_persistent_simulation_app(_test_g2_eval_environments, headless=True)


@requires_pack
def test_g2_eval_v2_environments():
    names = _tasks(pack.TASK_SCHEMA_CHECK)
    assert run_function_with_persistent_simulation_app(_test_g2_eval_v2_environments, headless=True, names=names)


@requires_pack
@pytest.mark.with_cameras
def test_g2_eval_v2_head_camera(tmp_path):
    names = _tasks(pack.TASK_SCHEMA_CHECK)
    directory = os.environ.get(IMAGE_DIR_ENV) or tmp_path
    assert run_function_with_persistent_simulation_app(
        _test_g2_eval_v2_head_camera, headless=True, enable_cameras=True, names=names, directory=directory
    )
