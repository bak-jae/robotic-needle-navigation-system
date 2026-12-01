# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""Read-only motion evaluation: this module NEVER publishes motor commands.

Write measurements only when the operator presses Save Before / Save After.
Encoder samples and detector results are buffered in memory until that click.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from collections import deque, OrderedDict
from datetime import datetime, timezone
import uuid

import numpy as np


class StationaryWindow:
    def __init__(self, duration=0.30, tolerance=0.02, freshness=0.15):
        self.duration, self.tolerance, self.freshness = duration, tolerance, freshness
        self.samples = deque()

    def add(self, timestamp, depth):
        if not math.isfinite(depth):
            self.samples.clear()
            return
        if self.samples and timestamp - self.samples[-1][0] > self.freshness:
            self.samples.clear()
        self.samples.append((timestamp, depth))
        while len(self.samples) > 1 and self.samples[1][0] <= timestamp-self.duration:
            self.samples.popleft()

    def ready(self, now):
        return (len(self.samples) >= 3
                and now-self.samples[-1][0] <= self.freshness
                and self.samples[-1][0]-self.samples[0][0] >= self.duration
                and max(d for _, d in self.samples)-min(d for _, d in self.samples)
                <= self.tolerance)


class EvaluationController:
    FIELDS = ('trial_id', 'stage', 'adjust_index', 'status', 'utc',
              'stationary_confirmed_monotonic', 'image_sequence', 'encoder_frame',
              'target_x512', 'target_y512', 'detected_x512', 'detected_y512',
              'dx512', 'dy512', 'error512', 'dx_image_mm', 'dy_image_mm',
              'error_mm', 'before_error_mm', 'improvement_mm', 'improvement_percent',
              'encoder_theta_deg', 'encoder_d_mm', 'cnn', 'used_kalman',
              'save_mode', 'result_age_ms', 'frame_age_ms', 'angle_correction_gain')

    def __init__(self, widget, qt):
        self.w = widget
        self.window = StationaryWindow()
        self.frames = OrderedDict()
        self.folder = None
        self.trial = None
        self.pending = None
        self.latest_result = None
        self.adjust_plan = None

    def safe(self, function, *args):
        """A logging failure must not alter the existing motor control path."""
        try:
            return function(*args)
        except Exception as exc:
            self.pending = None
            self.w.evaluationStatusLabel.setText('Recording error: '+str(exc))
            print('[NeedleNavigation:evaluation] '+str(exc), flush=True)

    def event(self, kind, **values):
        if self.folder is not None:
            with (self.folder/'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(event=kind, utc=self.utc(),
                                             monotonic=time.monotonic()) | values,
                                        allow_nan=False)+'\n')

    @staticmethod
    def utc():
        return datetime.now(timezone.utc).isoformat()

    def signature(self):
        v = self.w._legacy_widget
        return (float(v._preview_target_theta), float(v._preview_target_d),
                repr(self.w._image_geometry.signature))

    def session(self):
        if self.folder is not None:
            return
        self.folder = self.w._hello_epos_root()/'evaluation_recordings'/(
            datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:6])
        self.folder.mkdir(parents=True)
        sources = self.folder/'source_snapshot'
        sources.mkdir()
        module = Path(__file__).resolve().parents[1]
        files = [module/'NeedleNavigation.py', Path(__file__),
                 module/'NeedleNavigationLib/capture.py',
                 module/'NeedleNavigationLib/annotation.py',
                 module/'NeedleNavigationLib/image_geometry.py',
                 module/'tracker_runtime/capture_io.py',
                 module/'tracker_runtime/position_recording.py',
                 module/'tracker_runtime/pixel_coordinates.py',
                 module/'tracker_runtime/needle_realtime_tracker.py',
                 module/'tracker_runtime/ros2_needle_tracker_node.py',
                 module/'tracker_runtime/run_tracker.sh',
                 self.w._legacy_script_path()]
        hashes = {}
        for path in files:
            shutil.copy2(path, sources/path.name)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.event('session', source_sha256=hashes, stop_duration_s=0.3,
                   stop_peak_to_peak_mm=0.02, encoder_freshness_s=0.15,
                   metric='detector_based_target_error',
                   angle_correction_gain=getattr(self.w, '_adjustment_rotation_gain', 1.0),
                   sampling='manual button click; latest fresh valid detection while stationary')
        self.w.evaluationPathLabel.setText(str(self.folder))

    def start_move(self):
        # Motion callbacks only manage memory. They never create files.
        self.cancel('new Move')
        self.latest_result = None
        self.w.evaluationStatusLabel.setText('After Move, click Save Before Adjustment')

    def arm(self, stage):
        self.pending = dict(stage=stage, started=time.monotonic(), completed=None,
                            stopped=None)
        self.event('started', trial_id=self.trial['id'], stage=stage,
                   target=list(self.trial['target']), signature=list(self.trial['signature']),
                   linear_speed_mm_s=float(self.w._legacy_widget.linearVelocitySpin.value),
                   rotation_speed_tip_rpm=float(self.w._legacy_widget.thetaVelocitySpin.value),
                   retract_offset_mm=float(self.w.retractOffsetSpinBox.value),
                   registration_world_matrix=self.w._image_geometry._world_matrix(
                       self.w._probe_to_image_transform).tolist(),
                   volume_spacing=list(self.w.inputVolumeSelector.currentNode().GetSpacing()))

    def start_adjust(self, plan):
        self.adjust_plan = dict(plan)
        self.latest_result = None

    def finish_adjust(self, reason):
        self.latest_result = None

    def cancel(self, reason):
        self.trial = self.pending = None
        self.adjust_plan = None

    def frame(self, index, frame):
        # Frame indices identify the image/geometry publication, not receipt time
        # of the asynchronous detector result. Keep only a bounded raw buffer.
        self.frames[index] = (time.monotonic(), np.array(frame, copy=True))
        while len(self.frames) > 64:
            self.frames.popitem(last=False)

    def tick(self):
        """Compatibility no-op: timers cannot save measurements."""

    def result(self, values):
        self.latest_result = (tuple(values), time.monotonic(),
                              repr(self.w._image_geometry.signature))

    def snapshot(self):
        """Return the click-time observation; never queue a later automatic save."""
        w, v, now = self.w, self.w._legacy_widget, time.monotonic()
        if w._adjustment_active or w._correction_active or any(
            bool(getattr(v, flag, False)) for flag in ('_preview_move_running',
                '_is_execute_running', '_click_move_pending', '_home_move_pending')):
            raise ValueError('Wait for motion to finish, then click Save again')
        if not self.window.ready(now):
            raise ValueError('Linear axis is not stationary; click Save after it stops')
        if not bool(getattr(v, '_preview_has_target', False)):
            raise ValueError('Select a target before saving')
        if self.latest_result is None:
            raise ValueError('No detection available; click Save when the tip is detected')
        values, received, geometry = self.latest_result
        frame = self.frames.get(int(round(values[1])))
        if (now-received > 0.75 or frame is None or now-frame[0] > 0.75
                or frame[0] < self.window.samples[0][0]
                or geometry != repr(w._image_geometry.signature)):
            raise ValueError('Detection/frame is stale; wait for a fresh result and click Save')
        if values[2] < 0.5 or not all(math.isfinite(float(x)) for x in values[3:5]):
            raise ValueError('Tip not detected; nothing saved')
        return values, frame, now-received, now-frame[0]

    def save_before(self):
        values, frame, result_age, frame_age = self.snapshot()
        v = self.w._legacy_widget
        target = self.w._motor_target_to_tracker_point_512(
            v._preview_target_theta, v._preview_target_d)
        self.session()
        self.trial = dict(id=uuid.uuid4().hex[:12], signature=self.signature(),
                          target=tuple(target), baseline=None, adjust_index=0)
        self.adjust_plan = None
        self.arm('before')
        self.pending.update(stopped=time.monotonic(), result_age_ms=result_age*1000,
                            frame_age_ms=frame_age*1000)
        self.write_measurement(values, frame=frame)

    def save_after(self):
        if self.trial is None or self.trial['baseline'] is None:
            raise ValueError('Click Save Before Adjustment first')
        if self.signature() != self.trial['signature']:
            raise ValueError('Target/geometry changed; save a new Before measurement')
        values, frame, result_age, frame_age = self.snapshot()
        self.trial['adjust_index'] += 1
        self.arm('after')
        self.pending.update(stopped=time.monotonic(), result_age_ms=result_age*1000,
                            frame_age_ms=frame_age*1000)
        if self.adjust_plan is not None:
            self.event('adjust_plan', trial_id=self.trial['id'], plan=self.adjust_plan)
        self.write_measurement(values, frame=frame)

    def write_measurement(self, values, frame=None, status='ok'):
        t, p, v = self.trial, self.pending, self.w._legacy_widget
        row = dict(trial_id=t['id'], stage=p['stage'], adjust_index=t['adjust_index'],
                   status=status, utc=self.utc(), stationary_confirmed_monotonic=p['stopped'],
                   save_mode='manual', result_age_ms=p.get('result_age_ms'),
                   angle_correction_gain=getattr(self.w, '_adjustment_rotation_gain', 1.0),
                   frame_age_ms=p.get('frame_age_ms'),
                   target_x512=t['target'][0], target_y512=t['target'][1],
                   encoder_theta_deg=float(v._enc_theta), encoder_d_mm=float(v._enc_d))
        if values is not None:
            target = t['target']
            detected = tuple(values[3:5])
            a = np.array(self.w._tracker_point_512_to_world_ras(target))
            b = np.array(self.w._tracker_point_512_to_world_ras(detected))
            # Distances use the full volume/world transform, including parent
            # transforms. Image-axis components use its transformed unit axes.
            x_axis = np.array(self.w._tracker_point_512_to_world_ras((target[0]+1,target[1]), allow_outside_x=True))-a
            y_point = (target[0], target[1]+1 if target[1]<510 else target[1]-1)
            y_axis = (np.array(self.w._tracker_point_512_to_world_ras(y_point))-a)*(1 if target[1]<510 else -1)
            delta = b-a
            row.update(image_sequence=int(values[0]), encoder_frame=int(values[1]),
                       detected_x512=detected[0], detected_y512=detected[1],
                       dx512=detected[0]-target[0], dy512=detected[1]-target[1],
                       error512=math.hypot(detected[0]-target[0],detected[1]-target[1]),
                       dx_image_mm=float(delta@x_axis/np.linalg.norm(x_axis)),
                       dy_image_mm=float(delta@y_axis/np.linalg.norm(y_axis)),
                       error_mm=float(np.linalg.norm(delta)),
                       cnn=float(values[5]) if math.isfinite(values[5]) else None,
                       used_kalman=bool(values[6]))
            base = t['baseline']
            if p['stage'] == 'after' and base is not None:
                before = base['error_mm']
                row.update(before_error_mm=before, improvement_mm=before-row['error_mm'],
                           improvement_percent=100*(before-row['error_mm'])/before if before>1e-9 else None)
            prefix = self.folder/(t['id']+'_'+p['stage']+'_'+str(t['adjust_index']))
            np.save(str(prefix)+'_ultrasound.npy',frame[1])
            row['frame_published_monotonic'] = frame[0]
            row['raw_frame_file'] = prefix.name+'_ultrasound.npy'
            volume = self.w.inputVolumeSelector.currentNode()
            row['volume_spacing_mm'] = list(volume.GetSpacing())
            row['geometry_signature'] = repr(self.w._image_geometry.signature)
            row['target_world_ras_mm'], row['detected_world_ras_mm'] = a.tolist(), b.tolist()
        self.event('measurement', **row)
        path = self.folder/'measurements.csv'
        exists = path.exists()
        with path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.FIELDS, extrasaction='ignore')
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        self.pending = None
        if p['stage'] == 'before':
            t['baseline'] = row.copy()
        if values is None:
            message = 'Recording: no valid post-stop detection (saved as missing)'
        elif 'improvement_mm' in row:
            message = 'Before {:.2f} mm → After {:.2f} mm | improvement {:+.2f} mm'.format(
                row['before_error_mm'],row['error_mm'],row['improvement_mm'])
        elif p['stage'] == 'before':
            message = 'Before saved: {:.2f} mm | after Adjust, click Save After Adjustment'.format(row['error_mm'])
        else:
            message = 'Adjust error saved: {:.2f} mm | Move baseline missing'.format(row['error_mm'])
        self.w.evaluationStatusLabel.setText(message)

    def close(self):
        self.safe(self.cancel, 'module cleanup')
        self.frames.clear()
