"""Drive the actual Adjust state machine with simulated feedback; no devices."""
import ast
import math
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
import unittest

SOURCE = (Path(__file__).resolve().parents[2] / 'slicer_modules' / 'NeedleNavigation' / 'NeedleNavigation.py')
TREE = ast.parse(SOURCE.read_text())
CLASS = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'NeedleNavigationWidget')


class Timer:
    running = False
    def start(self): self.running = True
    def stop(self): self.running = False


class Tests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.commands = []
        self.plans = []
        self.controls = []
        self.finished = []
        self.captures = []
        self.text = ''
        env = dict(math=math, time=NS(monotonic=lambda: self.now))
        # Read real policy constants, including freshness/timeout defaults.
        for node in TREE.body:
            if isinstance(node, ast.Assign):
                try: value = ast.literal_eval(node.value)
                except (ValueError, TypeError): continue
                for target in node.targets:
                    if isinstance(target, ast.Name): env[target.id] = value
        selected = ['_on_adjust_clicked', '_on_iterative_adjust_clicked',
                    '_start_adjustment_run', '_adjustment_snapshot',
                    '_configure_adjust_tracking_roi', '_publish_adjust_tracking_phase',
                    '_command_adjustment_phase', '_on_adjustment_motion_tick',
                    '_begin_adjustment_redetection', '_on_adjustment_redetection_tick',
                    '_stop_adjustment', '_latest_encoder_point_512']
        for name in selected:
            fn = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == name)
            exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), env)
        self.w = w = NS()
        for name in selected: setattr(w, name, MethodType(env[name], w))
        w._initialized = True
        w._correction_active = False
        w._adjustment_active = False
        w._adjustment_plan = w._pending_adjustment_plan = None
        w._adjustment_goal_point_512 = None
        w._adjustment_cycle_count = w._adjustment_cycle_index = 0
        w._adjustment_phase = None
        w._adjust_tracking_roi_512 = None
        w._adjustment_timer = Timer()
        w._evaluation = None
        w._position_recording = None
        w._capture = NS(start_cycle_series=lambda goal, count: self.captures.append((0, goal, count)),
                        record_cycle=lambda cycle, goal, count: self.captures.append((cycle, goal, count)),
                        record_cycle_status=lambda *args: None,
                        update_cycle_review_controls=lambda: None)
        w._theta_state_count = w._linear_state_count = 1
        w._last_theta_state_monotonic = w._last_linear_state_monotonic = self.now
        w._encoder_tip_history_512 = {10: (140., 300.)}
        w.adjustCyclesSpinBox = NS(value=3)
        w.correctionArmCheckBox = NS(checked=False)
        w._legacy_widget = NS(_enc_theta=10., _cmd_theta=10., _enc_d=40., _cmd_d=40.,
            _preview_has_target=True, _preview_target_theta=10., _preview_target_d=40.,
            linearVelocitySpin=NS(value=60.), stop_all_motion=lambda: None)
        w._legacy_widget.set_sliders_to_command = self.command
        w._automatic_correction_enabled = lambda: False
        w._set_automatic_correction_checked = lambda _: None
        w._set_legacy_controls_enabled_for_correction = lambda _: None
        w._publish_correction_velocities = lambda **_: None
        w._restore_pre_correction_velocities = lambda: self.finished.append('restore')
        w._publish_adjust_tracking_control = lambda **kw: self.controls.append(kw)
        w._update_adjustment_controls = w._update_correction_controls = lambda: None
        w._refresh_tracking_overlay = lambda: None
        w.adjustmentStatusLabel = NS(setText=self.set_text)
        w._point_inside_adjustment_depth = lambda p: all(math.isfinite(v) for v in p) and 0 <= p[1] < 512
        w._motor_target_to_tracker_point_512 = lambda theta, d: (200., 300.) if theta == 10. else (999., 999.)
        w._build_adjustment_plan = self.plan
        self.result((180., 290.), sequence=50, frame=10)

    def set_text(self, text): self.text = text

    def result(self, point, sequence=None, frame=None):
        w = self.w
        old = getattr(w, '_latest_tracking_error_512', {})
        sequence = old.get('image_sequence', 50) + 1 if sequence is None else sequence
        frame = max(w._encoder_tip_history_512) + 1 if frame is None else frame
        w._encoder_tip_history_512[frame] = (140. + frame - 10, 300.)
        w._latest_tracking_error_512 = dict(valid=True, image_sequence=sequence,
            encoder_frame=frame, detected_tip=point,
            encoder_tip=w._encoder_tip_history_512[frame], received_monotonic=self.now)
        w._last_theta_state_monotonic = w._last_linear_state_monotonic = self.now

    def plan(self, snapshot, allow_zero_correction=False):
        self.plans.append(dict(snapshot))
        self.last_zero_allowed = allow_zero_correction
        return dict(snapshot, retract_d=20., target_theta=snapshot['current_theta'] + snapshot['target_error_x']*.01,
                    target_d=snapshot['current_d'] + snapshot['target_error_y']*.01)

    def command(self, theta, depth):
        self.commands.append((theta, depth))
        self.w._legacy_widget._cmd_theta = theta
        self.w._legacy_widget._cmd_d = depth

    def tick(self):
        self.now += .05
        self.w._on_adjustment_motion_tick()

    def arrive(self):
        w = self.w
        w._legacy_widget._enc_theta = w._legacy_widget._cmd_theta
        w._legacy_widget._enc_d = w._legacy_widget._cmd_d
        w._last_theta_state_monotonic = w._last_linear_state_monotonic = self.now + .05
        self.tick()

    def complete_insertion(self):
        self.assertEqual(self.w._adjustment_phase, 'retract')
        for _ in range(3): self.arrive()
        self.assertEqual(self.w._adjustment_phase, 'await_detection')

    def new_detection(self, point):
        if self.w._adjustment_active and self.w._adjustment_phase == 'await_detection':
            self.now = max(self.now, self.w._adjustment_phase_started_monotonic + .51)
            self.tick()
        self.now += .05
        self.result(point)
        self.tick()

    def test_three_cycles_use_distinct_detections_and_finish_with_fresh_final_error(self):
        w = self.w
        w._on_iterative_adjust_clicked()
        for point in [(190., 295.), (197., 299.), (199., 300.)]:
            self.complete_insertion()
            self.new_detection(point)
        self.assertEqual(len(self.commands), 9)
        self.assertEqual([p['detected_tip'] for p in self.plans], [(180., 290.), (190., 295.), (197., 299.)])
        self.assertEqual([p['target_error_x'] for p in self.plans], [20., 10., 3.])
        self.assertFalse(w._adjustment_active)
        self.assertFalse(w._adjustment_timer.running)
        self.assertIn('Completed 3/3', self.text)
        self.assertIn('final target error=1.0 px', self.text)
        self.assertEqual(self.finished, ['restore'])
        self.assertEqual([entry[0] for entry in self.captures], [0, 1, 2, 3])
        self.assertTrue(all(entry[1] == (200., 300.) for entry in self.captures))

    def test_adjust_button_ignores_iterative_count_and_runs_once(self):
        self.w.adjustCyclesSpinBox.value = 3
        self.w._on_adjust_clicked()
        self.complete_insertion()
        self.new_detection((190., 295.))
        self.assertEqual(len(self.commands), 3)
        self.assertFalse(self.w._adjustment_active)
        self.assertEqual(self.captures, [])

    def test_capture_failure_prevents_the_next_reinsertion(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        def fail(*_): raise OSError('disk full')
        self.w._capture.record_cycle = fail
        self.new_detection((190., 295.))
        self.assertFalse(self.w._adjustment_active)
        self.assertEqual(len(self.commands), 3)
        self.assertIn('cycle capture failed', self.text)

    def test_iterative_button_with_count_one_runs_one_cycle(self):
        self.w.adjustCyclesSpinBox.value = 1
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.new_detection((190., 295.))
        self.assertEqual(len(self.commands), 3)
        self.assertFalse(self.w._adjustment_active)

    def test_other_button_cannot_interrupt_an_active_run(self):
        self.w._on_iterative_adjust_clicked()
        self.w._on_adjust_clicked()
        self.assertTrue(self.w._adjustment_active)
        self.assertTrue(self.w._adjustment_iterative)
        self.assertEqual(len(self.commands), 1)
        self.w._on_iterative_adjust_clicked()
        self.assertFalse(self.w._adjustment_active)
        self.w._legacy_widget._enc_d = self.w._legacy_widget._cmd_d
        self.w._legacy_widget._enc_theta = self.w._legacy_widget._cmd_theta
        self.w._on_adjust_clicked()
        self.w._on_iterative_adjust_clicked()
        self.assertTrue(self.w._adjustment_active)
        self.assertFalse(self.w._adjustment_iterative)
        self.assertEqual(self.w._adjustment_cycle_count, 1)

    def test_button_states_show_only_the_active_mode_stop_action(self):
        fn = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == '_update_adjustment_controls')
        env = dict(math=math)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), env)
        class Button:
            enabled = False
            def setText(self, text): self.text = text
        self.w.adjustButton = Button()
        self.w.iterativeAdjustButton = Button()
        for iterative in (False, True):
            self.w._adjustment_active = True
            self.w._adjustment_iterative = iterative
            env['_update_adjustment_controls'](self.w)
            self.assertEqual(self.w.adjustButton.enabled, not iterative)
            self.assertEqual(self.w.iterativeAdjustButton.enabled, iterative)
            self.assertFalse(self.w.adjustCyclesSpinBox.enabled)
            self.assertEqual(self.w.adjustButton.text, 'Adjust' if iterative else 'Stop Adjust')
            self.assertEqual(self.w.iterativeAdjustButton.text, 'Stop Iterative Adj.' if iterative else 'Iterative Adj.')

    def test_ready_refresh_does_not_disable_buttons_during_a_click(self):
        fn = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == '_update_adjustment_controls')
        env = dict(math=math)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), env)

        class Button:
            def __init__(self):
                self._enabled = True
                self.disabled_count = 0
            @property
            def enabled(self): return self._enabled
            @enabled.setter
            def enabled(self, value):
                self._enabled = value
                if not value: self.disabled_count += 1
            def setText(self, text): self.text = text

        self.w.adjustButton = Button()
        self.w.iterativeAdjustButton = Button()
        self.w.adjustmentPlanLabel = NS(setText=lambda _: None)
        self.w._adjustment_snapshot = lambda: (True, 'ready', {})
        self.w._build_adjustment_plan = lambda _, **kwargs: dict(
            ik_workspace_limited=False, angle_gain_limited=False,
            target_error_x=1., target_error_y=1., source_error_norm=1.4,
            retract_offset=3., retract_distance=10., current_theta=10.,
            target_theta=11., current_d=40., target_d=41., rotation_correction_gain=1.3)
        for _ in range(20):
            env['_update_adjustment_controls'](self.w)
        self.assertEqual(self.w.adjustButton.disabled_count, 0)
        self.assertEqual(self.w.iterativeAdjustButton.disabled_count, 0)

        self.w._adjustment_snapshot = lambda: (False, 'no result', None)
        env['_update_adjustment_controls'](self.w)
        self.assertFalse(self.w.adjustButton.enabled)
        self.assertFalse(self.w.iterativeAdjustButton.enabled)

    def test_count_and_original_goal_are_frozen_for_whole_run(self):
        self.w._on_iterative_adjust_clicked()
        self.w.adjustCyclesSpinBox.value = 9
        self.w._legacy_widget._preview_target_theta = 30.
        self.complete_insertion()
        self.new_detection((190., 295.))
        self.assertEqual(self.w._adjustment_cycle_count, 3)
        self.assertEqual(self.plans[1]['goal_point'], (200., 300.))

    def test_queued_pre_stop_result_does_not_start_another_cycle(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        for _ in range(3): self.tick()
        self.assertEqual(len(self.commands), 3)
        self.assertEqual(self.w._adjustment_phase, 'await_detection')

    def test_new_receipt_and_sequence_with_old_encoder_frame_are_rejected(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.now += .51
        self.tick()
        self.now += .05
        self.result((190., 295.), frame=10)
        self.tick()
        self.assertEqual(len(self.commands), 3)

    def test_missing_detection_times_out_without_replaying_a_plan(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.w._latest_tracking_error_512['valid'] = False
        self.now += 10.1
        self.tick()
        self.assertFalse(self.w._adjustment_active)
        self.assertEqual(len(self.commands), 3)
        self.assertIn('detection refresh timed out', self.text)

    def test_stop_while_waiting_prevents_any_future_reinsertion(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.w._on_iterative_adjust_clicked()
        self.new_detection((190., 295.))
        self.assertEqual(len(self.commands), 3)
        self.assertFalse(self.w._adjustment_active)

    def test_roi_radius_stays_one_hundred_across_cycles(self):
        self.w._on_iterative_adjust_clicked()
        first = self.w._adjust_tracking_roi_512[2]
        self.complete_insertion()
        self.new_detection((190., 295.))
        second = self.w._adjust_tracking_roi_512[2]
        self.assertEqual(first, 100.)
        self.assertEqual(second, 100.)

    def test_zero_remaining_error_still_allows_requested_next_reinsertion(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.new_detection((200., 300.))
        self.assertTrue(self.last_zero_allowed)
        self.assertEqual(self.w._adjustment_phase, 'retract')
        self.assertEqual(self.w._adjustment_cycle_index, 2)

    def test_replanning_failure_stops_before_sending_another_command(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        def fail(*_, **__): raise RuntimeError('unreachable')
        self.w._build_adjustment_plan = fail
        self.new_detection((190., 295.))
        self.assertEqual(len(self.commands), 3)
        self.assertFalse(self.w._adjustment_active)
        self.assertIn('unreachable', self.text)

    def test_next_round_requires_fresh_motor_feedback(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.now += .51
        self.tick()
        self.now += .05
        self.result((190., 295.))
        self.w._last_linear_state_monotonic = self.now - 1.
        self.tick()
        self.assertEqual(len(self.commands), 3)
        self.assertIn('motor encoder feedback is stale', self.text)

    def test_half_second_delay_discards_early_results_and_requires_a_new_frame(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.now += .1
        self.result((190., 295.))
        self.tick()
        self.assertEqual(len(self.commands), 3)
        self.now = self.w._adjustment_phase_started_monotonic + .51
        self.tick()
        self.tick()
        self.assertEqual(len(self.commands), 3)
        self.now += .05
        self.result((195., 298.))
        self.tick()
        self.assertEqual(len(self.commands), 4)
        self.assertEqual(self.plans[-1]['detected_tip'], (195., 298.))

    def test_follow_roi_and_relative_prior_resume_for_each_insertion(self):
        self.w._on_iterative_adjust_clicked()
        self.complete_insertion()
        self.new_detection((190., 295.))
        self.complete_insertion()
        moving = [c for c in self.controls if c.get('follow_encoder_center')]
        self.assertEqual(len(moving), 2)
        self.assertTrue(all(c['relative_motion_enabled'] for c in moving))

    def test_actual_planner_permits_zero_delta_only_for_explicit_repeat(self):
        fn = next(n for n in CLASS.body if isinstance(n, ast.FunctionDef) and n.name == '_build_adjustment_plan')
        env = dict(math=math, ADJUST_ROTATION_CORRECTION_GAIN=1.3)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), env)
        widget = NS(_point_inside_adjustment_depth=lambda _: True,
            _tracker_point_512_to_motion_xy=lambda *_, **__: (1., 2.),
            _solve_motion_xy_motor_target=lambda *_: (10., 40.),
            _legacy_namespace=dict(THETA_MIN_DEG=0, THETA_MAX_DEG=35, D_MIN_MM=0, D_MAX_MM=55),
            _image_reference_retract_depth=lambda *_: (20., 20.),
            _adjustment_path_stays_inside_image=lambda *_: (True, None),
            _motor_target_to_tracker_point_512=lambda *_: (200., 300.),
            retractOffsetSpinBox=NS(value=3.))
        snapshot = dict(current_theta=10., current_d=40., encoder_tip=(200., 300.),
            target_error_x=0., target_error_y=0., image_sequence=5,
            goal_point=(200., 300.), target_error_norm=0.)
        with self.assertRaisesRegex(RuntimeError, 'already at the encoder state'):
            env['_build_adjustment_plan'](widget, snapshot)
        plan = env['_build_adjustment_plan'](widget, snapshot, allow_zero_correction=True)
        self.assertEqual((plan['target_theta'], plan['target_d'], plan['retract_d']), (10., 40., 20.))


if __name__ == '__main__': unittest.main()
