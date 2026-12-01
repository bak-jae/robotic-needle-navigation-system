"""Offline geometry regressions. No real checkpoint, ROS, Slicer or motor startup.

Use independently specified phantom positions and saved physical image matrices
to check the complete model-index -> native pixel -> Slicer/capture chain.
"""
import ast
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = (Path(__file__).resolve().parents[2] / 'slicer_modules' / 'NeedleNavigation')
sys.path.insert(0, str(ROOT/'tracker_runtime'))
import pixel_coordinates as pixels
import needle_realtime_tracker as tr
from capture_io import export_capture

spec = importlib.util.spec_from_file_location('geometry_annotation', ROOT/'NeedleNavigationLib/annotation.py')
annotation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(annotation)


def slicer_method(name):
    tree = ast.parse((ROOT/'NeedleNavigation.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'NeedleNavigationWidget')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(np=np, math=math, _pixels=pixels)
    exec(compile(ast.Module(body=[fn],type_ignores=[]), 'NeedleNavigation.py', 'exec'), ns)
    return ns[name]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The model mock returns known heatmap coordinates; there is no accuracy
        # claim about the trained CNN, and no model file is ever opened.
        with patch.object(tr.torch, 'load', return_value=tr.SmallUNet().state_dict()):
            cls.tracker = tr.NeedleRealtimeTracker('unused.pt',device='cpu',start_after_valid_encoder_frames=0)

    def setUp(self):
        self.tracker.reset()
        self.tracker.configure_adjust_roi(False)

    def infer_at(self, column, row, shape=(512,479)):
        heatmap = np.zeros((128,128),np.float32)
        heatmap[row,column] = 1.
        self.tracker.model = lambda _: torch.from_numpy(heatmap[None,None])
        return self.tracker.update(np.zeros(shape,np.uint8),tr.EncoderState(tip_x=column*4.,tip_y=row*4.))

    def test_single_resize_matches_training_input_not_two_resamplings(self):
        rng = np.random.default_rng(42)
        frame = rng.integers(0,256,(512,479),dtype=np.uint8)
        resize = getattr(Image,'Resampling',Image).BILINEAR
        expected = np.asarray(Image.fromarray(frame).resize((128,128),resize)).astype(np.float32)/255.
        with patch.object(tr.cv2, 'resize', side_effect=AssertionError('Unexpected intermediate resampling')):
            native = self.tracker._prepare_native_gray(frame)
            actual = self.tracker._model_input_array(native)
        self.assertEqual(native.shape,(512,479))
        np.testing.assert_array_equal(actual,expected)
        twice = cv2.resize(cv2.resize(frame,(512,512)),(128,128))
        self.assertFalse(np.array_equal(actual,twice.astype(np.float32)/255.))

    def test_point_phantoms_land_on_native_pixels_in_all_overlay_paths(self):
        overlay = slicer_method('_tracking_overlay_rgb')
        # Rectangular, square, and landscape inputs exercise independent X/Y scale.
        for shape in [(512,479),(512,512),(480,640),(300,799)]:
            for col,row in [(0,0),(32,48),(64,64),(100,90),(127,127)]:
                with self.subTest(shape=shape,index=(col,row)):
                    self.tracker.reset()
                    result = self.infer_at(col,row,shape)
                    self.assertTrue(result.detected)
                    h,w = shape
                    expected = (round(col*w/128),round(row*h/128))
                    self.assertEqual(pixels.raster_point((result.final_x,result.final_y),shape),expected)
                    frame = np.zeros(shape,np.uint8)
                    tracker_rgb = self.tracker.draw_overlay(frame,result)
                    # Result cross intersects at the independently known phantom pixel.
                    self.assertTrue(np.any(tracker_rgb[expected[1],expected[0]]))
                    widget = NS(_latest_tracking_point_512=(result.final_x,result.final_y),
                        _selected_target_for_arrow_512=lambda:None,
                        showEncoderComparisonArrowCheckBox=NS(checked=False),
                        _adjust_start_detection_512=None)
                    rgb = overlay(widget,frame)
                    np.testing.assert_array_equal(rgb[expected[1],expected[0]],(255,0,0))
                    with tempfile.TemporaryDirectory() as directory:
                        payload = export_capture(Path(directory)/'frame',frame,result,
                            NS(tip_x=result.final_x,tip_y=result.final_y),{})
                        self.assertAlmostEqual(payload['points_native']['cnn'][0],col*w/128)
                        self.assertAlmostEqual(payload['points_native']['cnn'][1],row*h/128)
                        saved = np.load(Path(directory)/'frame/comparison_rgb.npy')
                        np.testing.assert_array_equal(saved[expected[1],expected[0]],(255,0,0))

    def test_slicer_and_saved_capture_world_positions_match_physical_phantom(self):
        matrix = np.array([[0.,-40.9/512,0.,21.],
                           [38.5/479,0.,0.,-12.],
                           [0.,0.,.2,4.],[0.,0.,0.,1.]])
        class Matrix:
            def MultiplyPoint(self, point, output):
                output[:] = matrix@point
        volume = NS(GetIJKToRASMatrix=lambda _:None,GetParentTransformNode=lambda:None)
        widget = NS(inputVolumeSelector=NS(currentNode=lambda:volume),
            _latest_projection=np.zeros((512,479),np.uint8),
            _legacy_widget=NS(),_legacy_namespace={})
        fn = slicer_method('_tracker_point_512_to_world_ras')
        fn.__globals__['vtk'] = NS(vtkMatrix4x4=Matrix)
        metadata = dict(dimensions=[479,512],points_512={},
            slicer_reference_at_click=dict(ijk_to_ras=matrix.tolist(),image_to_world=np.eye(4).tolist()))
        for native in [(0.,0.),(478.,0.),(0.,511.),(478.,511.),(125.25,211.75)]:
            canonical = pixels.to_canonical(native,(512,479))
            expected = (matrix@np.array([478-native[0],511-native[1],0.,1.]))[:3]
            np.testing.assert_allclose(fn(widget,canonical),expected,atol=1e-12)
            np.testing.assert_allclose(annotation.world_from_canonical(canonical,metadata),expected,atol=1e-12)
            np.testing.assert_allclose(annotation.canonical_from_world(expected,metadata),canonical,atol=1e-10)

    def test_no_global_peak_fallback_when_fixed_roi_has_no_heatmap_cell(self):
        self.tracker.configure_adjust_roi(True,900.,900.,10.)
        result = self.infer_at(64,64)
        self.assertFalse(result.detected)
        self.assertEqual(result.reason,'no_candidate_in_roi')
        # Even a tiny circle between cell centres must not select elsewhere.
        self.tracker.configure_adjust_roi(True,2.,2.,.1)
        result = self.infer_at(64,64)
        self.assertFalse(result.detected)

    def test_malformed_heatmaps_and_off_image_kalman_are_not_detections(self):
        frame = np.zeros((512,479),np.uint8)
        encoder = tr.EncoderState(tip_x=256.,tip_y=256.)
        for heatmap in [np.zeros((64,64),np.float32),np.full((128,128),np.nan,np.float32)]:
            self.tracker.model = lambda _,h=heatmap:torch.from_numpy(h[None,None])
            result = self.tracker.update(frame,encoder)
            self.assertFalse(result.detected)
            self.assertEqual(result.reason,'invalid_heatmap')
        self.tracker.configure_adjust_roi(True,256.,256.,400.)
        self.assertTrue(self.infer_at(40,40).detected)
        with patch.object(self.tracker.kalman,'update',return_value=(700.,700.)):
            result = self.infer_at(60,60)
        self.assertFalse(result.detected)
        self.assertEqual(result.reason,'tip_outside_image')

    def test_edge_rounding_is_clipped_but_outside_points_are_rejected(self):
        self.assertEqual(pixels.raster_point((511.99,511.99),(512,479)),(478,511))
        for point in [(-1.,5.),(512.,5.),(2.,float('nan')),(float('inf'),2.)]:
            self.assertIsNone(pixels.raster_point(point,(512,479)))


if __name__ == '__main__':
    unittest.main()
