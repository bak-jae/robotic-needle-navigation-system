"""Record Start lifecycle, exact input association, and correction decisions; no devices."""
import ast
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=(Path(__file__).resolve().parents[2] / 'slicer_modules' / 'NeedleNavigation')
sys.path.insert(0,str(ROOT/'tracker_runtime'))
import position_recording as rec
import needle_realtime_tracker as tr
import test_adjust_repeated_cycles as cycles


class Timer:
    def __init__(self,*args):
        self.timeout=NS(connect=lambda fn:None)
        self.active=False
    def setInterval(self,value): pass
    def start(self): self.active=True
    def stop(self): self.active=False


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.folder=self.root/'seq_test';self.folder.mkdir()
        self.control=self.root/'control.json'
        legacy=NS(_recording_session_dir=str(self.folder),_volume_frame_index=10,
                  volumeInfoLabel=NS(setText=lambda text:None))
        self.entries=[]
        legacy.start_recording=lambda:True
        legacy.stop_recording=lambda:None
        legacy.append_recording_log_entry=self.entries.append
        self.w=NS(legacyContainer=None,_legacy_widget=legacy,
                  _capture=NS(reference_context=lambda:{'spacing':[.0798828125,.0798828125,.2]}))
        self.controller=rec.RecordingController(self.w,NS(QTimer=Timer),self.control)
        self.tracker=rec.TrackerPositionRecorder(self.control)
        self.frame=np.arange(479*512,dtype=np.uint8).reshape(512,479)
        self.result=tr.TrackingResult(detected=True,final_x=200.,final_y=300.,
            cnn_x=456.,cnn_y=340.,cnn_peak_value=.9,used_kalman=True,reason='final_score')
        self.encoder=tr.EncoderState(tip_x=180.,tip_y=320.)
        self.meta=dict(image_sequence=7,encoder_frame=11,tracker_run_id='test',encoder_age_sec=.03)

    def tearDown(self): self.tmp.cleanup()

    def start(self): self.assertTrue(self.w._legacy_widget.start_recording())

    def test_start_stop_and_inflight_context_do_not_mix_sessions(self):
        self.assertIsNone(self.tracker.context())
        self.start();context=self.tracker.context()
        self.assertIsNotNone(context)
        self.w._legacy_widget.stop_recording()
        self.assertIsNone(self.tracker.context())
        # Already received inputs may finish in the old session after Record Stop.
        self.tracker.record(context,self.frame,self.result,self.encoder,self.meta)
        self.assertTrue((self.folder/'tracking_positions.csv').is_file())
        self.assertFalse(self.controller.timer.active)
        self.assertFalse(json.loads(self.control.read_text())['active'])

    def test_exact_frame_and_three_distinct_points_survive_roundtrip(self):
        self.start()
        self.tracker.record(self.tracker.context(),self.frame,self.result,self.encoder,self.meta)
        row=json.loads((self.folder/'tracking_positions.jsonl').read_text())
        self.assertEqual(row['encoder_512'],[180.,320.])
        self.assertEqual(row['cnn_512'],[456.,340.])
        self.assertEqual(row['multimodal_512'],[200.,300.])
        self.assertEqual(row['encoder_frame'],11)
        self.assertEqual(row['image_sha256'],hashlib.sha256(self.frame.tobytes()).hexdigest())
        np.testing.assert_array_equal(cv2.imread(str(self.folder/row['image_file']),0),self.frame)
        self.assertAlmostEqual(row['points_native']['cnn'][0],456.*479/512)
        with (self.folder/'tracking_positions.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['cnn_x512'],'456.0')

    def test_warmup_or_lost_detection_records_null_not_previous_point(self):
        self.start()
        missing=tr.TrackingResult(detected=False,reason='encoder_needle_not_visible')
        self.tracker.record(self.tracker.context(),self.frame,missing,tr.EncoderState(),self.meta)
        row=json.loads((self.folder/'tracking_positions.jsonl').read_text())
        for key in ('encoder_512','cnn_512','multimodal_512'):
            self.assertIsNone(row[key])
        self.assertFalse(row['detected'])

    def test_malformed_expired_or_stopped_control_is_ignored(self):
        for data in [[],{'heartbeat_unix':'bad'}, {'active':True,'heartbeat_unix':time.time()-6},
                     {'active':False,'heartbeat_unix':time.time()}, {'active':True,'heartbeat_unix':time.time()}]:
            self.control.write_text(json.dumps(data))
            self.assertIsNone(self.tracker.context())

    def test_correction_snapshot_is_exact_and_separate_from_later_results(self):
        self.start()
        snapshot=dict(image_sequence=51,encoder_frame=25,detected_tip=(150.,250.),
            encoder_tip=(170.,260.),goal_point=(200.,300.),
            target_error_x=50.,target_error_y=50.,target_error_norm=2**.5*50)
        plan=dict(target_theta=25.,target_d=49.,retract_d=20.,source_detection=dict(snapshot))
        self.controller.record_adjustment('correction_used',snapshot,2,3,plan)
        snapshot['detected_tip']=(199.,299.)
        self.controller.record_adjustment('post_insertion_detection',snapshot,2,3)
        rows=[json.loads(s) for s in (self.folder/'adjustment_positions.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['detected_512'],[150.,250.])
        self.assertEqual(rows[0]['issued_plan']['source_detection']['detected_tip'],[150.,250.])
        self.assertEqual(rows[1]['detected_512'],[199.,299.])
        self.w._legacy_widget.stop_recording()
        self.controller.record_adjustment('correction_used',snapshot,3,3,plan)
        self.assertEqual(len((self.folder/'adjustment_positions.jsonl').read_text().splitlines()),2)

    def test_legacy_image_rows_keep_volume_frame_association(self):
        self.w._legacy_widget.append_recording_log_entry({'frame_id':3,'encoder':{'theta_deg':12.}})
        self.assertEqual(self.entries[0]['source_volume_frame_index'],11)
        self.assertEqual(self.entries[0]['frame_id'],3)

    def test_failed_record_start_does_not_activate_logging(self):
        self.w._legacy_widget.stop_recording()
        legacy=NS(start_recording=lambda:False,stop_recording=lambda:None,
            append_recording_log_entry=lambda entry:None)
        rec.RecordingController(NS(legacyContainer=None,_legacy_widget=legacy),NS(QTimer=Timer),self.control)
        self.assertFalse(legacy.start_recording())
        self.assertIsNone(self.tracker.context())

    def test_cnn_is_preserved_if_adjust_roi_has_no_candidates(self):
        with patch.object(tr.torch,'load',return_value=tr.SmallUNet().state_dict()):
            t=tr.NeedleRealtimeTracker('unused.pt',start_after_valid_encoder_frames=0)
        t.configure_adjust_roi(True,-1000.,-1000.,1.)
        heat=tr.torch.zeros((1,1,128,128));heat[0,0,20,30]=1.
        t.model=lambda tensor:heat
        result=t.update(self.frame,tr.EncoderState(tip_x=100.,tip_y=100.))
        self.assertFalse(result.detected)
        self.assertEqual((result.cnn_x,result.cnn_y),(120.,80.))

    def test_three_adjustments_record_the_same_snapshots_used_by_planner(self):
        self.start()
        h=cycles.Tests();h.setUp()
        h.w._position_recording=self.controller
        h.w._on_iterative_adjust_clicked()
        for tip in [(190.,295.),(197.,299.),(199.,300.)]:
            h.complete_insertion();h.new_detection(tip)
        rows=[json.loads(s) for s in (self.folder/'adjustment_positions.jsonl').read_text().splitlines()]
        used=[row for row in rows if row['event']=='correction_used']
        arrived=[row for row in rows if row['event']=='post_insertion_detection']
        self.assertEqual([row['cycle_index'] for row in used],[1,2,3])
        self.assertEqual([row['detected_512'] for row in used],
                         [list(plan['detected_tip']) for plan in h.plans])
        self.assertEqual([row['detected_512'] for row in arrived],
                         [[190.,295.],[197.,299.],[199.,300.]])
        self.assertEqual([row['image_sequence'] for row in used],
                         [plan['image_sequence'] for plan in h.plans])
        self.assertFalse(h.w._adjustment_active)

    def test_single_adjustment_also_records_used_and_post_settle_points(self):
        self.start()
        h=cycles.Tests();h.setUp();h.w._position_recording=self.controller
        h.w._on_adjust_clicked();h.complete_insertion();h.new_detection((190.,295.))
        rows=[json.loads(s) for s in (self.folder/'adjustment_positions.jsonl').read_text().splitlines()]
        self.assertEqual([row['event'] for row in rows],['correction_used','post_insertion_detection'])
        self.assertEqual([row['cycle_count'] for row in rows],[1,1])

    def test_actual_ros_image_callback_records_and_keeps_existing_result_contract(self):
        self.start()
        tree=ast.parse((ROOT/'tracker_runtime/ros2_needle_tracker_node.py').read_text())
        nodeclass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NeedleTrackerNode')
        env=dict(time=time,math=math,EncoderState=tr.EncoderState,Path=Path,
                 atomic_json=rec.atomic_json,utc=rec.utc,cv2=cv2,
                 process_requests=lambda *args,**kwargs:None,Image=object,
                 Float64MultiArray=lambda:NS(layout=NS()),MultiArrayDimension=lambda **kw:NS(**kw))
        for name in ('on_image','publish_result'):
            fn=next(n for n in nodeclass.body if isinstance(n,ast.FunctionDef) and n.name==name)
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'adapter-test','exec'),env)
        published=[]
        tracker=NS(update=lambda frame,encoder:self.result,
            args=NS(cnn_weight=1.),adjust_roi_512=None,adjust_follow_encoder_center=False,
            adjust_relative_motion_enabled=False,encoder_static_hold_threshold_px=5.,
            encoder_static_hold_min_jump_px=30.,conditional_kalman_jump_threshold_px=30.,
            draw_overlay=lambda *args,**kw:np.zeros((*self.frame.shape,3),np.uint8))
        node=NS(position_recorder=self.tracker,bridge=NS(imgmsg_to_cv2=lambda *args,**kw:self.frame,
            cv2_to_imgmsg=lambda *args,**kw:NS()),image_sequence=0,last_image_shape=None,
            latest_encoder_state=self.encoder,latest_encoder_shape=self.frame.shape,
            last_encoder_time=time.monotonic(),max_encoder_age_sec=.25,
            latest_encoder_frame_index=11,tracker=tracker,tracker_run_id='callback',
            capture_model_path='model.pt',capture_root=self.root/'captures',
            _last_recording_warning=-math.inf,get_logger=lambda:NS(warning=lambda text:None),
            publish_error=lambda result:None,result_pub=NS(publish=published.append),
            overlay_pub=NS(publish=lambda msg:None),display=False,final_only=True)
        node.publish_result=lambda result:env['publish_result'](node,result)
        msg=NS(header=NS(stamp=NS(sec=1,nanosec=2)))
        env['on_image'](node,msg)
        self.assertEqual(len(published),1)
        self.assertEqual(len(published[0].data),8)
        self.assertEqual(published[0].data[3:5],[200.,300.])
        row=json.loads((self.folder/'tracking_positions.jsonl').read_text())
        self.assertEqual(row['tracker_run_id'],'callback')
        self.assertEqual(row['cnn_512'],[456.,340.])
        self.assertEqual(row['encoder_512'],[180.,320.])
        with patch.object(self.tracker,'record',side_effect=OSError('disk full')):
            env['on_image'](node,msg)
        self.assertEqual(len(published),2)
        status=json.loads((self.folder/'tracking_recording_status.json').read_text())
        self.assertEqual(status['status'],'error')

    def test_settle_folder_distinguishes_wait_from_fresh_result_wait(self):
        self.start()
        started=time.monotonic()-.1
        self.controller.begin_settle(1,3,(210.,310.),started,.5)
        context=self.tracker.context()
        self.tracker.record(context,self.frame,self.result,self.encoder,self.meta)
        later=dict(context,input_received_monotonic=started+.6)
        self.tracker.record(later,self.frame,self.result,self.encoder,dict(self.meta,image_sequence=8))
        folder=self.folder/context['settle_window']['relative_folder']
        rows=[json.loads(s) for s in (folder/'tracking_positions.jsonl').read_text().splitlines()]
        self.assertEqual([r['period'] for r in rows],['settle_0p5s','await_fresh_result'])
        self.assertEqual([r['cycle_index'] for r in rows],[1,1])
        self.assertEqual(len(list((folder/'frames').glob('*.png'))),2)
        for row in rows:
            np.testing.assert_array_equal(cv2.imread(str(folder/row['image_file']),0),self.frame)
        self.controller.end_settle('cancelled')
        self.assertNotIn('settle_window',self.tracker.context())

    def test_selected_post_wait_result_exports_exact_original_and_overlay(self):
        self.start()
        self.controller.begin_settle(2,3,(210.,310.),time.monotonic()-.6,.5)
        context=self.tracker.context()
        folder=self.folder/context['settle_window']['relative_folder']
        self.tracker.record(context,self.frame,self.result,self.encoder,self.meta)
        snapshot=dict(image_sequence=7,encoder_frame=11,detected_tip=(200.,300.),
                      encoder_tip=(180.,320.),goal_point=(210.,310.),
                      result_received_monotonic=time.monotonic())
        self.controller.record_adjustment('post_insertion_detection',snapshot,2,3)
        payload=json.loads((folder/'selected_result.json').read_text())
        self.assertEqual(payload['status'],'matched')
        self.assertEqual(payload['tracking_result']['cnn_512'],[456.,340.])
        np.testing.assert_array_equal(cv2.imread(str(folder/'selected_frame.png'),0),self.frame)
        self.assertFalse(np.array_equal(cv2.imread(str(folder/'selected_overlay.png'),0),self.frame))
        self.assertNotIn('settle_window',self.tracker.context())

    def test_no_nearest_frame_substitution_for_unmatched_selected_result(self):
        self.start()
        self.controller.begin_settle(1,1,(210.,310.),time.monotonic(),.5)
        context=self.tracker.context();folder=self.folder/context['settle_window']['relative_folder']
        self.tracker.record(context,self.frame,self.result,self.encoder,self.meta)
        self.controller.end_settle('accepted',dict(image_sequence=99,encoder_frame=11,
            detected_tip=(200.,300.),goal_point=(210.,310.)))
        self.assertEqual(json.loads((folder/'selected_result.json').read_text())['status'],'source_frame_not_found')
        self.assertFalse((folder/'selected_frame.png').exists())

    def test_tail_reader_handles_long_rows_partial_line_and_limit(self):
        p=self.root/'long.jsonl'
        rows=[dict(index=n,text='x'*70000) for n in range(4)]
        p.write_text('\n'.join(json.dumps(row) for row in rows)+'\n{"incomplete":',encoding='utf-8')
        self.assertEqual([r['index'] for r in rec.recent_tracking_rows(p,2)],[3,2])
        self.assertEqual([r['index'] for r in rec.recent_tracking_rows(p,10)],[3,2,1,0])


if __name__=='__main__': unittest.main()
