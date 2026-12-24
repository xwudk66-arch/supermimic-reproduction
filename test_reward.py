"""A5 regression checks. Run from the repo root with python -m unittest -v test_reward."""
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from environment import MotionTrackingEnv
from motion import get_pose_at_time, load_clip
from reward import MotionTrackingReward
from sim import G1sim


class RewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = G1sim(Path("assets/unitree_g1/scene.xml"))

    def setUp(self):
        self.q = self.sim.model.qpos0.copy()
        self.v = np.zeros(self.sim.model.nv)
        self.a = np.zeros(self.sim.model.nu)
        self.sim.reset(self.q, self.v)
        self.r = MotionTrackingReward(self.sim.model)
        self.r.update_reference(self.q, self.v)

    def errors(self):
        return self.r.compute_tracking_errors(
            self.r.get_body_states(self.sim.data), self.r.get_body_states(self.r.ref_data)
        )

    def test_ids(self):
        ids = np.asarray(self.r.tracked_body_ids)
        self.assertTrue(np.issubdtype(ids.dtype, np.integer))
        self.assertEqual(len(set(ids)), 14)
        self.assertEqual(ids[0], self.sim.model.body("pelvis").id)

    def test_reference_independent(self):
        q = self.q.copy()
        q[0] += 0.3
        self.r.update_reference(q, self.v)
        self.assertAlmostEqual(self.sim.data.qpos[0], 0)
        self.assertAlmostEqual(self.r.ref_data.body("pelvis").xpos[0], 0.3)

    def test_distinct_body_velocities(self):
        self.v[6] = 1.0  # Only the left hip moves.
        self.sim.reset(self.q, self.v)
        states = self.r.get_body_states(self.sim.data)
        for key in ("pos", "lin_vel", "ang_vel"):
            self.assertEqual(states[key].shape, (14, 3))
        self.assertEqual(states["rot"].shape, (14, 3, 3))
        for key in ("lin_vel", "ang_vel"):
            np.testing.assert_allclose(states[key][0], 0, atol=1e-10)
            self.assertGreater(np.linalg.norm(states[key]), 0.1)

    def test_translation(self):
        self.q[0] += 0.3
        self.sim.reset(self.q, self.v)
        e = self.errors()
        self.assertAlmostEqual(e["body_pos"], 0.09)
        self.assertAlmostEqual(e["root_pos"], 0.09)
        self.assertAlmostEqual(self.r.compute_reward(self.sim.data, self.a, self.a),
                               0.02 * (3.5 + 1.5 * np.exp(-1)))

    def test_root_rotation(self):
        self.q[3:7] = Rotation.from_euler("z", 90, degrees=True).as_quat(scalar_first=True)
        self.sim.reset(self.q, self.v)
        e = self.errors()
        self.assertAlmostEqual(e["root_rot"], (np.pi / 2) ** 2)
        self.assertAlmostEqual(e["body_rot"], (np.pi / 2) ** 2)

    def test_tracking_weights(self):
        scales = dict(body_pos=.3, body_rot=.4, body_lin_vel=1., body_ang_vel=3.14,
                      root_pos=.3, root_rot=.4)
        for key, scale in scales.items():
            errors = dict.fromkeys(scales, 0.)
            errors[key] = scale ** 2
            weight = .5 if key.startswith("root") else 1.
            self.assertAlmostEqual(self.r.compute_tracking_reward(errors),
                                   5 - weight * (1 - np.exp(-1)))

    def test_smoothness(self):
        action = self.a.copy()
        action[0] = 1
        self.assertAlmostEqual(self.r.compute_penalty(self.q, action, action), 0.)
        self.assertAlmostEqual(self.r.compute_penalty(self.q, action, self.a), -.1)

    def test_both_joint_limits(self):
        self.q[7] = self.sim.model.jnt_range[1, 1] + 0.1
        self.q[8] = self.sim.model.jnt_range[2, 0] - 0.2
        self.assertAlmostEqual(self.r.compute_penalty(self.q, self.a, self.a), -.6)

    def test_actual_joint_limits(self):
        # Freeze the tracking component to isolate which robot gets penalized.
        from unittest.mock import patch
        self.q[7] = self.sim.model.jnt_range[1, 1] + 0.1
        self.sim.reset(self.q, self.v)
        with patch.object(self.r, "compute_tracking_reward", return_value=5.):
            self.assertAlmostEqual(self.r.compute_reward(self.sim.data, self.a, self.a), .096)

    def test_height_threshold(self):
        # Use exactly representable heights for the strict 0.25 m boundary.
        self.q[2] = 0.75
        self.r.update_reference(self.q, self.v)
        for delta, expected in [(0., False), (.25, False), (.251, True), (-.251, True)]:
            with self.subTest(delta=delta):
                q = self.q.copy()
                q[2] += delta
                self.sim.reset(q, self.v)
                self.assertEqual(self.r.check_termination(self.sim.data), expected)

    def test_tilt_and_yaw(self):
        for axis, expected in [("z", False), ("x", True)]:
            with self.subTest(axis=axis):
                self.q[3:7] = Rotation.from_euler(axis, 90, degrees=True).as_quat(scalar_first=True)
                self.sim.reset(self.q, self.v)
                self.assertEqual(self.r.check_termination(self.sim.data), expected)

    def test_walk_rollout(self):
        clip = load_clip(Path("data/lafan1/g1/walk1_subject1.csv"))
        dt = self.sim.control_dt
        poses = [get_pose_at_time(clip, i * dt) for i in range(52)]
        vs = [self.sim.compute_velocity(a, b, dt) for a, b in zip(poses, poses[1:])]
        self.sim.reset(poses[0], vs[0])
        self.r.update_reference(poses[0], vs[0])
        self.assertAlmostEqual(self.r.compute_reward(self.sim.data, self.a, self.a), .1)
        env = MotionTrackingEnv(self.sim, np.random.default_rng(42))
        env.reset_history(env.get_observation())
        for i in range(1, 51):
            action = env.add_action_noise(self.a)
            self.sim.step(env.action_to_control(action))
            self.r.update_reference(poses[i], vs[i])
            r = self.r.compute_reward(self.sim.data, action, env.previous_action)
            self.assertTrue(np.isfinite(r) and r <= .1 + 1e-12)
            self.assertAlmostEqual(self.sim.data.time, i * dt)
            env.previous_action = action.copy()
            env.update_history(env.get_observation())
            if self.r.check_termination(self.sim.data):
                break
        self.assertGreater(i, 1)
