"""User-specified hold boundaries, in normal and Adjust modes; no real model."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

RUNTIME=(Path(__file__).resolve().parents[2] / 'slicer_modules' / 'NeedleNavigation' / 'tracker_runtime')
sys.path.insert(0,str(RUNTIME))
import needle_realtime_tracker as m


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(m.torch,'load',return_value=m.SmallUNet().state_dict()):
            cls.tracker=m.NeedleRealtimeTracker('unused.pt',device='cpu')

    def select(self,delta,previous_x=102.,adjust=False,history=True,previous_encoder=True,enabled=True):
        t=self.tracker
        t.reset()
        t.configure_adjust_roi(adjust,256.,256.,400.,relative_motion_enabled=True)
        t.cnn_static_hold_enabled=enabled
        if history:
            t.tracking_history.append(dict(final_x=previous_x,final_y=100.,
                encoder_tip=(100.,100.) if previous_encoder else None))
        heatmap=np.zeros((128,128),np.float32)
        heatmap[25,33]=.9
        # Isolate hold logic from the candidate ranking: inject one selected
        # candidate at (132,100) to exercise inclusive numeric boundaries exactly.
        with patch.object(m,'topk_points',return_value=[(33,25,.9)]):
            return t._select_candidate(heatmap,np.zeros_like(heatmap),(100.+delta,100.))[0]

    def test_encoder_motion_is_at_most_five(self):
        for adjust in (False,True):
            for delta,held in [(0.,True),(1.,True),(4.999999,True),(5.,True),(5.000001,False)]:
                with self.subTest(adjust=adjust,delta=delta):
                    s=self.select(delta,adjust=adjust)
                    self.assertEqual(s['selection_reason']=='encoder_static_hold',held)
                    self.assertEqual(s['x'],102. if held else 132.)

    def test_candidate_jump_is_at_least_thirty(self):
        for adjust in (False,True):
            for previous_x,held in [(132.,False),(120.,False),(102.000001,False),
                                    (102.,True),(101.999999,True)]:
                with self.subTest(adjust=adjust,previous_x=previous_x):
                    s=self.select(0.,previous_x=previous_x,adjust=adjust)
                    self.assertEqual(s['selection_reason']=='encoder_static_hold',held)

    def test_first_candidate_is_never_held(self):
        for adjust in (False,True):
            self.assertEqual(self.select(0.,adjust=adjust,history=False)['selection_reason'],'final_score')

    def test_missing_previous_encoder_does_not_freeze_candidate(self):
        self.assertEqual(self.select(0.,previous_encoder=False)['selection_reason'],'final_score')

    def test_disable_switch_remains_effective(self):
        self.assertEqual(self.select(0.,enabled=False)['selection_reason'],'final_score')

    def test_hold_retains_previous_final_point_and_zeroes_effective_jump(self):
        s=self.select(4.9)
        self.assertEqual((s['x'],s['y']),(102.,100.))
        self.assertEqual(s['previous_jump_px'],0.)
        self.assertEqual((self.tracker.encoder_static_hold_threshold_px,
                          self.tracker.encoder_static_hold_min_jump_px),(5.,30.))

    def test_kalman_output_starts_at_thirty_after_hold(self):
        t=self.tracker
        with patch.object(t,'model',return_value=m.torch.zeros((1,1,128,128))):
            for jump,used in [(12.,False),(29.999999,False),(30.,True),(30.000001,True)]:
                with self.subTest(jump=jump):
                    t.reset()
                    t.configure_adjust_roi(False)
                    t.visible_run_count=t.start_after_valid_encoder_frames
                    t.was_visible=True
                    t.tracking_history.append(dict(final_x=100.,final_y=100.,encoder_tip=(100.,100.)))
                    selected=dict(x=100.+jump,y=100.)
                    with patch.object(t,'_select_candidate',return_value=(selected,None,True,110.,100.)):
                        result=t.update(np.zeros((512,512),np.uint8),m.EncoderState(tip_x=110.,tip_y=100.))
                    self.assertTrue(result.detected)
                    self.assertEqual(result.used_kalman,used)


if __name__=='__main__':
    unittest.main()
