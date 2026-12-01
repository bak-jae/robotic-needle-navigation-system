"""Exercise moving Adjust search masks and Slicer phase wiring without devices."""
import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

MODULE = (Path(__file__).resolve().parents[2] / 'slicer_modules' / 'NeedleNavigation')
sys.path.insert(0, str(MODULE / 'tracker_runtime'))
import needle_realtime_tracker as tracking


def method(path, name, **namespace):
    tree = ast.parse(path.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    env = dict(math=math, ADJUST_TRACKING_ROI_RADIUS_512_PX=100., **namespace)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), env)
    return env[name]


class Tests(unittest.TestCase):
    def setUp(self):
        with patch.object(tracking.torch, 'load', return_value=tracking.SmallUNet().state_dict()):
            self.t = tracking.NeedleRealtimeTracker('unused.pt', device='cpu', topk=1)
        self.t.configure_adjust_roi(True, 100., 100., 32., follow_encoder_center=True)

    def select(self, encoder, points):
        heatmap = np.zeros((128, 128), np.float32)
        for x, y, value in points:
            heatmap[y // 4, x // 4] = value
        return self.t._select_candidate(heatmap, np.zeros_like(heatmap), encoder)[0]

    def test_roi_follows_each_frame_encoder_instead_of_press_time_centre(self):
        for centre in [(200., 200.), (300., 320.), (420., 400.)]:
            with self.subTest(centre=centre):
                s = self.select(centre, [(100, 100, 1.), (int(centre[0]), int(centre[1]), .8)])
                self.assertEqual((s['x'], s['y']), centre)

    def test_candidate_outside_original_radius_is_not_admitted(self):
        s = self.select((300., 300.), [(336, 300, 1.), (320, 300, .8)])
        self.assertEqual((s['x'], s['y']), (320., 300.))
        self.assertEqual(self.t.adjust_roi_512[2], 32.)

    def test_missing_encoder_does_not_use_fixed_circle_or_global_peak(self):
        self.assertIsNone(self.select(None, [(100, 100, 1.)]))

    def test_legacy_fixed_circle_remains_compatible(self):
        self.t.configure_adjust_roi(True, 100., 100., 32.)
        s = self.select((300., 300.), [(100, 100, .8), (300, 300, 1.)])
        self.assertEqual((s['x'], s['y']), (100., 100.))

    def test_disable_restores_normal_roi_and_clears_follow_flag(self):
        self.t.configure_adjust_roi(False)
        self.assertFalse(self.t.adjust_follow_encoder_center)
        self.assertIsNone(self.t.adjust_roi_512)
        s = self.select((300., 300.), [(300, 300, .8), (100, 100, 1.)])
        self.assertEqual((s['x'], s['y']), (300., 300.))

    def test_slicer_uses_fixed_radius_and_enables_follow_only_for_reinsertion(self):
        configure = method(MODULE / 'NeedleNavigation.py', '_configure_adjust_tracking_roi')
        publish = method(MODULE / 'NeedleNavigation.py', '_publish_adjust_tracking_phase')
        calls = []
        widget = NS(_adjust_tracking_roi_512=None, _publish_adjust_tracking_control=lambda **kw: calls.append(kw))
        configure(widget, {'detected_tip': (100., 100.), 'goal_point': (160., 180.)})
        self.assertEqual(widget._adjust_tracking_roi_512, (130., 140., 100.))
        for phase in ['retract', 'rotate', 'move_to_target']:
            publish(widget, phase)
        self.assertEqual([c['follow_encoder_center'] for c in calls], [False, False, True])
        self.assertEqual([c['relative_motion_enabled'] for c in calls], [True, False, True])

    def test_radius_stays_one_hundred_for_small_zero_and_large_error(self):
        configure = method(MODULE / 'NeedleNavigation.py', '_configure_adjust_tracking_roi')
        widget = NS(_adjust_tracking_roi_512=None)
        configure(widget, {'detected_tip': (100., 100.), 'goal_point': (140., 100.)})
        self.assertEqual(widget._adjust_tracking_roi_512, (120., 100., 100.))
        configure(widget, {'detected_tip': (100., 100.), 'goal_point': (100., 100.)})
        self.assertEqual(widget._adjust_tracking_roi_512, (100., 100., 100.))
        configure(widget, {'detected_tip': (0., 0.), 'goal_point': (500., 500.)})
        self.assertEqual(widget._adjust_tracking_roi_512, (250., 250., 100.))

    def test_reported_cnn_peak_is_admitted_by_post_insertion_radius(self):
        # seq_017 cycle 2: the global CNN peak was 42.19px from the centre,
        # outside the old 7.63px ROI. At first post-reset selection it is valid.
        self.t.reset()
        self.t.configure_adjust_roi(True,324.,270.,100.,relative_motion_enabled=False)
        selected=self.select((322.,272.),[(360,292,.8566),(328,276,.5)])
        self.assertEqual((selected['x'],selected['y']),(360.,292.))

    def test_completion_freezes_latest_encoder_centre_for_post_adjust_and_restart(self):
        finish = method(MODULE / 'NeedleNavigation.py', '_stop_adjustment')
        calls = []
        widget = NS(_evaluation=None, _adjustment_timer=None, _position_recording=None,
            _adjustment_phase='move_to_target', _adjust_tracking_roi_512=(130., 140., 70.),
            _latest_encoder_point_512=lambda: (300.5, 320.25),
            _publish_adjust_tracking_control=lambda **kw: calls.append(kw),
            _restore_pre_correction_velocities=lambda: None,
            _set_legacy_controls_enabled_for_correction=lambda _: None,
            adjustmentStatusLabel=NS(setText=lambda _: None),
            _update_adjustment_controls=lambda: None, _update_correction_controls=lambda: None)
        finish(widget, 'complete')
        self.assertEqual(widget._adjust_tracking_roi_512, (300.5, 320.25, 70.))
        self.assertFalse(calls[0].get('follow_encoder_center', False))
        self.assertFalse(calls[0]['relative_motion_enabled'])
        self.assertIsNone(widget._adjustment_phase)

    def test_ros_optional_seventh_flag_and_legacy_six_value_messages(self):
        receive = method(MODULE / 'tracker_runtime/ros2_needle_tracker_node.py',
                         'on_adjust_control', Float64MultiArray=object)
        calls = []
        node = NS(tracker=NS(configure_adjust_roi=lambda **kw: calls.append(kw)))
        for data in [[1, 100, 100, 70, 1, 1], [1, 100, 100, 70, 1, 1, 1]]:
            receive(node, NS(data=data))
        self.assertEqual([c['follow_encoder_center'] for c in calls], [False, True])


if __name__ == '__main__':
    unittest.main()
