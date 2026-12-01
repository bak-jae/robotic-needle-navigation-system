"""P68 profile and actual candidate score regressions; no real model or ROS."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str((Path(__file__).resolve().parents[2] / 'slicer_modules' / 'NeedleNavigation' / 'tracker_runtime')))
import needle_realtime_tracker as m


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(m.torch,'load',return_value=m.SmallUNet().state_dict()):
            cls.t=m.NeedleRealtimeTracker('unused.pt',device='cpu',topk=1)

    def select(self,history=True,adjust=False,relative=True,mode='gaussian'):
        t=self.t;t.reset();t.args.displacement_mode=mode
        t.configure_adjust_roi(adjust,128.,128.,100.,relative_motion_enabled=relative)
        if history:t.tracking_history.append(dict(final_x=100.7,final_y=108.,encoder_tip=(140.,140.)))
        heatmap=np.zeros((128,128),np.float32);heatmap[32,32]=.8
        selected,expected,*_=t._select_candidate(heatmap,np.zeros_like(heatmap),(160.,160.))
        self.assertEqual((selected['x'],selected['y']),(128.,128.))
        return selected,expected,float(heatmap[32,32])

    def test_constructor_defaults_match_report_and_custom_hold(self):
        a=self.t.args
        self.assertEqual((a.tip_sigma_px,a.displacement_sigma_px,a.trajectory_sigma_px),(21.1,7.3,5.7))
        self.assertEqual((a.cnn_weight,a.tip_weight,a.displacement_weight,a.trajectory_weight),(1.,.5,.5,.25))
        self.assertEqual((self.t.encoder_static_hold_threshold_px,self.t.encoder_static_hold_min_jump_px),(5.,30.))

    def test_positive_gaussian_at_one_sigma_is_added(self):
        s,p,cnn=self.select()
        self.assertAlmostEqual(s['displacement_error_px'],7.3)
        self.assertAlmostEqual(s['displacement_score'],math.exp(-.5))
        tip=math.exp(-(32**2+32**2)/(2*21.1**2))
        self.assertAlmostEqual(s['final_score'],cnn+.5*tip+.5*math.exp(-.5),places=6)

    def test_missing_history_adds_no_displacement_score(self):
        s,p,cnn=self.select(history=False)
        self.assertIsNone(p);self.assertIsNone(s['displacement_score'])
        tip=math.exp(-(32**2+32**2)/(2*21.1**2))
        self.assertAlmostEqual(s['final_score'],cnn+.5*tip,places=6)

    def test_legacy_penalty_is_available_only_when_requested(self):
        s,p,cnn=self.select(mode='penalty')
        tip=math.exp(-(32**2+32**2)/(2*21.1**2))
        self.assertIsNone(s['displacement_score'])
        self.assertAlmostEqual(s['final_score'],cnn+.5*tip-.5,places=6)

    def test_adjust_translation_uses_gaussian_without_tip_or_trajectory(self):
        s,p,cnn=self.select(adjust=True,relative=True)
        self.assertAlmostEqual(s['final_score'],cnn+.5*math.exp(-.5),places=6)
        self.assertEqual(s['trajectory_score'],0.)

    def test_adjust_rotation_and_completion_use_cnn_only(self):
        s,p,cnn=self.select(adjust=True,relative=False)
        self.assertIsNone(p)
        self.assertAlmostEqual(s['final_score'],cnn,places=6)

    def test_invalid_mode_and_width_are_rejected_before_model_load(self):
        with self.assertRaises(ValueError):m.NeedleRealtimeTracker('unused.pt',displacement_mode='unknown')
        with self.assertRaises(ValueError):m.NeedleRealtimeTracker('unused.pt',displacement_sigma_px=0.)


if __name__=='__main__':unittest.main()
