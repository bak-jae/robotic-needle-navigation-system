# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""Disk-only recording shared by Slicer and the external tracker; no motor API.

The existing ROS contracts stay unchanged. An atomic, leased control file tells
the tracker which Record Start session owns new inputs. Each tracker row comes
from ONE inference call, with its exact input PNG. Encoder geometry is the prior
actually passed to that call, not a claim of hardware timestamp synchronization.
"""
import csv
import hashlib
import json
import math
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


CONTROL_PATH = Path(__file__).resolve().parent / '.position_recording_control.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    """Unavailable numbers are JSON null, never stale coordinates or NaN."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def point(x, y):
    if x is None or y is None:
        return None
    x, y = float(x), float(y)
    return [x, y] if math.isfinite(x) and math.isfinite(y) else None


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')
    os.replace(str(temporary), str(path))


def append_row(folder, name, payload, fields):
    """Separate files have single writers: tracker rows vs Slicer decisions."""
    folder = Path(folder)
    payload = clean(payload)
    with (folder / (name + '.jsonl')).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')
    path = folder / (name + '.csv')
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        if new:
            writer.writeheader()
        writer.writerow({key: payload.get(key) for key in fields})


def add_point(row, key, value):
    row[key + '_512'] = value
    row[key + '_x512'] = value[0] if value else None
    row[key + '_y512'] = value[1] if value else None


TRACKING_FIELDS = ('utc', 'recorded_monotonic', 'session_id', 'tracker_run_id', 'image_sequence', 'encoder_frame',
                   'input_received_unix', 'image_file', 'image_sha256', 'width', 'height',
                   'encoder_x512', 'encoder_y512', 'cnn_x512', 'cnn_y512',
                   'multimodal_x512', 'multimodal_y512', 'detected', 'cnn_peak_value',
                   'used_kalman', 'reason', 'encoder_age_sec')
ADJUST_FIELDS = ('utc', 'recorded_monotonic', 'result_received_monotonic', 'session_id', 'event', 'cycle_index', 'cycle_count',
                 'image_sequence', 'encoder_frame', 'detected_x512', 'detected_y512',
                 'encoder_x512', 'encoder_y512', 'target_x512', 'target_y512',
                 'target_error_x', 'target_error_y', 'target_error_norm',
                 'target_theta', 'target_d', 'retract_d')


class TrackerPositionRecorder:
    def __init__(self, control_path=CONTROL_PATH):
        self.control_path = Path(control_path)

    def context(self):
        """Latch session at image receipt so Stop cannot relabel in-flight work."""
        try:
            control = json.loads(self.control_path.read_text(encoding='utf-8'))
            now = time.time()
            age = now - float(control.get('heartbeat_unix', 0))
            if not control.get('active') or not 0 <= age <= 5:
                return None
            if not isinstance(control.get('folder'), str) or not control.get('session_id'):
                return None
        except (OSError, ValueError, TypeError, AttributeError):
            return None
        control['input_received_unix'] = now
        control['input_received_monotonic'] = time.monotonic()
        return control

    def record(self, context, frame, result, encoder, metadata):
        if context is None:
            return
        import cv2
        folder = Path(context['folder'])
        images = folder / 'tracking_frames'
        images.mkdir(exist_ok=True)
        sequence = int(metadata['image_sequence'])
        # A fresh recorder instance/process gets its own prefix, avoiding filename
        # collisions when the tracker is restarted during a single recording.
        prefix = str(metadata['tracker_run_id'])
        relative = 'tracking_frames/' + prefix + '_%08d.png' % sequence
        if not cv2.imwrite(str(folder / relative), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError('Failed to save exact tracking input ' + relative)
        row = dict(metadata, utc=utc(), session_id=context['session_id'],
                   recorded_monotonic=time.monotonic(),
                   input_received_unix=context['input_received_unix'], image_file=relative,
                   image_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                   width=int(frame.shape[1]), height=int(frame.shape[0]),
                   detected=bool(result.detected), used_kalman=bool(result.used_kalman),
                   reason=result.reason, cnn_peak_value=result.cnn_peak_value)
        add_point(row, 'encoder', point(encoder.tip_x, encoder.tip_y))
        add_point(row, 'cnn', point(result.cnn_x, result.cnn_y))
        add_point(row, 'multimodal', point(result.final_x, result.final_y) if result.detected else None)
        row['coordinate_system'] = 'canonical_512; x right, y down'
        row['points_native'] = {
            key: [row[key + '_x512'] * row['width'] / 512.,
                  row[key + '_y512'] * row['height'] / 512.]
            if row[key + '_512'] is not None else None
            for key in ('encoder', 'cnn', 'multimodal')}
        row['encoder_association'] = 'latest non-stale matching-size geometry at inference; not hardware-synchronized'
        append_row(folder, 'tracking_positions', row, TRACKING_FIELDS)
        window = context.get('settle_window')
        if window is not None:
            received = context['input_received_monotonic']
            if received >= window['started_monotonic']:
                destination = folder / window['relative_folder']
                (destination / 'frames').mkdir(parents=True, exist_ok=True)
                name = Path(relative).name
                shutil.copy2(folder / relative, destination / 'frames' / name)
                period = ('settle_0p5s' if received < window['started_monotonic'] + window['wait_sec']
                          else 'await_fresh_result')
                subset = dict(row, image_file='frames/' + name,
                              session_image_file=relative, period=period,
                              cycle_index=window['cycle_index'], cycle_count=window['cycle_count'])
                append_row(destination, 'tracking_positions', subset,
                           TRACKING_FIELDS + ('period', 'cycle_index', 'cycle_count'))
        atomic_json(folder / 'tracking_recording_status.json',
                    dict(utc=utc(), status='last_frame_written', last_image_sequence=sequence,
                         tracker_run_id=prefix, session_id=context['session_id']))


class RecordingController:
    """Attach to the existing Record Start/Stop methods without editing legacy UI."""
    def __init__(self, widget, qt, control_path=CONTROL_PATH):
        self.w = widget
        self.control_path = Path(control_path)
        self.session = None
        self.adjust_run_id = None
        self.timer = qt.QTimer(widget.legacyContainer)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(lambda: self.safe(self.heartbeat))
        legacy = widget._legacy_widget
        start, stop, append = legacy.start_recording, legacy.stop_recording, legacy.append_recording_log_entry

        def start_recording():
            success = start()
            if success:
                self.safe(self.start, legacy._recording_session_dir)
            return success

        def stop_recording():
            self.safe(self.stop)
            return stop()

        def append_entry(entry):
            # Legacy writes the raw frame BEFORE incrementing this counter. The
            # publication timer subsequently observes its incremented value.
            entry = dict(entry, source_volume_frame_index=int(legacy._volume_frame_index) + 1)
            return append(entry)

        legacy.start_recording = start_recording
        legacy.stop_recording = stop_recording
        legacy.append_recording_log_entry = append_entry

    def safe(self, callback, *args):
        try:
            return callback(*args)
        except Exception as exc:
            text = 'Position recording error: ' + str(exc)
            print('[NeedleNavigation:recording] ' + text, flush=True)
            self.w._legacy_widget.volumeInfoLabel.setText(text)

    def start(self, folder):
        folder = Path(folder).resolve()
        self.session = dict(folder=str(folder), session_id=folder.name,
                            started_utc=utc(), active=True)
        self.adjust_run_id = None
        try:
            geometry = self.w._capture.reference_context()
        except Exception as exc:
            geometry = {'unavailable': str(exc)}
        atomic_json(folder / 'position_recording.json', dict(self.session,
                    slicer_reference_at_record_start=geometry,
                    coordinate_system='canonical_512; x right, y down',
                    cnn_definition='global heatmap argmax before ROI/priors/hold/Kalman',
                    multimodal_definition='final tracking output including hold and conditional Kalman',
                    correction_definition='exact accepted snapshot used to construct an issued Adjust plan',
                    missing_values='null/empty CSV; CNN unavailable while inference is gated',
                    tracking_files=['tracking_positions.jsonl', 'tracking_positions.csv', 'tracking_frames/'],
                    correction_files=['adjustment_positions.jsonl', 'adjustment_positions.csv'],
                    settle_folder='adjust_settle/<run>/cycle_NNN/',
                    note='Tracker must be running. The existing recording_log.json retains encoder joint values and native pixels.'))
        atomic_json(folder / 'tracking_recording_status.json',
                    dict(utc=utc(), status='waiting_for_tracker', session_id=self.session['session_id']))
        self.heartbeat()
        self.timer.start()

    def heartbeat(self):
        if self.session is not None:
            atomic_json(self.control_path, dict(self.session, heartbeat_unix=time.time()))

    def stop(self):
        self.timer.stop()
        if self.session is not None:
            self.safe(self.end_settle, 'Record Stop')
            self.session['active'] = False
            self.session['stopped_utc'] = utc()
            try:
                self.heartbeat()
                path = Path(self.session['folder']) / 'position_recording.json'
                metadata = json.loads(path.read_text(encoding='utf-8'))
                metadata.update(active=False, stopped_utc=self.session['stopped_utc'])
                atomic_json(path, metadata)
            finally:
                self.session = None

    def record_adjustment(self, event, snapshot, cycle, count, plan=None):
        if self.session is None or not self.session.get('active'):
            return
        if event == 'correction_used' and cycle == 1:
            self.adjust_run_id = datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
        if event == 'post_insertion_detection':
            self.end_settle('accepted', snapshot)
        row = dict(snapshot, utc=utc(), session_id=self.session['session_id'],
                   recorded_monotonic=time.monotonic(),
                   event=event, cycle_index=int(cycle), cycle_count=int(count))
        for key, source in [('detected', 'detected_tip'), ('encoder', 'encoder_tip'), ('target', 'goal_point')]:
            value = snapshot.get(source)
            add_point(row, key, point(*value) if value is not None else None)
        if plan is not None:
            row['issued_plan'] = plan
            for key in ('target_theta', 'target_d', 'retract_d'):
                row[key] = plan[key]
        row['coordinate_system'] = 'canonical_512; x right, y down'
        row['source_definition'] = ('post-settle snapshot; not a time average' if event == 'post_insertion_detection'
                                    else 'accepted snapshot that generated the issued correction plan')
        append_row(self.session['folder'], 'adjustment_positions', row, ADJUST_FIELDS)

    def begin_settle(self, cycle, count, goal, started_monotonic, wait_sec):
        """Group only inputs received after insertion stopped, through acceptance."""
        if self.session is None or not self.session.get('active'):
            return
        if self.adjust_run_id is None:
            self.adjust_run_id = datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
        relative = 'adjust_settle/' + self.adjust_run_id + '/cycle_%03d' % cycle
        folder = Path(self.session['folder']) / relative
        folder.mkdir(parents=True, exist_ok=True)
        window = dict(relative_folder=relative, cycle_index=int(cycle), cycle_count=int(count),
                      started_utc=utc(), started_monotonic=float(started_monotonic),
                      wait_sec=float(wait_sec), goal_point=list(goal))
        atomic_json(folder / 'window.json', dict(window, status='collecting',
                    definition='Tracker inputs received during the 0.5 s wait and subsequent fresh-result wait; no temporal averaging'))
        self.session['settle_window'] = window
        self.heartbeat()

    def end_settle(self, reason, snapshot=None):
        if self.session is None:
            return
        window = self.session.pop('settle_window', None)
        if window is None:
            return
        # Close collection first; an already latched inference may still finish.
        self.heartbeat()
        root = Path(self.session['folder'])
        folder = root / window['relative_folder']
        atomic_json(folder / 'window.json', dict(window, status=str(reason), ended_utc=utc(),
                    ended_monotonic=time.monotonic(), accepted_snapshot=snapshot))
        if snapshot is not None:
            export_settle_selection(root, folder, snapshot)


def export_settle_selection(root, folder, snapshot):
    """Resolve the actual accepted result, never the nearest/latest alternative."""
    root, folder = Path(root), Path(folder)
    matches = []
    path = root / 'tracking_positions.jsonl'
    if path.exists():
        for row in recent_tracking_rows(path):
            if (row.get('image_sequence') == snapshot['image_sequence']
                    and row.get('encoder_frame') == snapshot['encoder_frame']
                    and row.get('multimodal_512') == list(snapshot['detected_tip'])
                    and row.get('recorded_monotonic', math.inf)
                        <= snapshot.get('result_received_monotonic', math.inf)):
                matches.append(row)
    selected = max(matches, key=lambda row: row['recorded_monotonic']) if matches else None
    payload = dict(status='matched' if selected else 'source_frame_not_found',
                   accepted_snapshot=snapshot, tracking_result=selected,
                   definition='Exact post-wait result accepted by the correction sequencer')
    atomic_json(folder / 'selected_result.json', payload)
    if selected is None:
        return
    import cv2
    shutil.copy2(root / selected['image_file'], folder / 'selected_frame.png')
    image = cv2.imread(str(folder / 'selected_frame.png'), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError('Cannot read selected tracking frame')
    height, width = image.shape[:2]
    styles = [(selected.get('encoder_512'), (0,255,255), cv2.MARKER_CROSS),
              (selected.get('cnn_512'), (255,255,0), cv2.MARKER_SQUARE),
              (selected.get('multimodal_512'), (0,0,255), cv2.MARKER_TILTED_CROSS)]
    for position, color, marker in styles:
        if position is not None and 0 <= position[0] < 512 and 0 <= position[1] < 512:
            center = (round(position[0]*width/512), round(position[1]*height/512))
            cv2.drawMarker(image, center, color, marker, 16, 2)
    goal = snapshot.get('goal_point')
    if goal is not None and 0 <= goal[0] < 512 and 0 <= goal[1] < 512:
        cv2.circle(image, (round(goal[0]*width/512), round(goal[1]*height/512)), 4, (0,255,0), -1)
    if not cv2.imwrite(str(folder / 'selected_overlay.png'), image):
        raise OSError('Cannot write selected overlay')


def recent_tracking_rows(path, limit=256):
    """Read a bounded tail, keeping long recording sessions off the UI hot path."""
    with Path(path).open('rb') as stream:
        stream.seek(0, 2)
        position = stream.tell()
        pending = b''
        yielded = 0
        while position > 0:
            size = min(65536, position)
            position -= size
            stream.seek(position)
            parts = (stream.read(size) + pending).split(b'\n')
            pending = parts.pop(0)
            for line in reversed(parts):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue  # A live writer may not have finished its last row.
                yield row
                yielded += 1
                if yielded >= limit:
                    return
        if pending.strip() and yielded < limit:
            try:
                yield json.loads(pending)
            except (ValueError, UnicodeError):
                return
