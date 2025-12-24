
import unittest
from unittest.mock import MagicMock, patch, mock_open
import numpy as np
import sys
import os

# Add src to python path to allow importing modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from detectors import (
    color_detector,
    structure_detector,
    motion_detector,
    rhythm_detector,
    keyframe_detector,
    shot_size_detector
)

class TestDetectors(unittest.TestCase):

    def setUp(self):
        # Create a dummy video path
        self.video_path = "dummy_video.mp4"
        self.shots = [(0.0, 1.0)] # 1 second shot
        self.frame_step = 1

    @patch('cv2.VideoCapture')
    def test_analyze_structure_for_shots(self, mock_cap):
        # Mock video capture behavior
        mock_video = MagicMock()
        mock_cap.return_value = mock_video
        mock_video.isOpened.return_value = True
        # Mock video parameters: 100x100 resolution, 4 fps (low fps to reduce needed frames)
        mock_video.get.side_effect = lambda prop: 100 if prop in [3, 4] else 4
        
        # Shot is 0.0 to 1.0s. 
        # start_frame = int(0 * 4) + 1 = 1
        # end_frame = int(1 * 4) - 1 = 3
        # range(1, 3, 1) -> frames 1, 2. (2 loop iterations)
        
        # Create frames: 
        blank_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        line_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(20, 80):
            line_frame[i, i] = [255, 255, 255]

        # We need at least 2 frames + 1 for potential extra call or just to be safe. 
        # Actually structure detector loops range(start, end).
        # We provide enough frames:
        mock_video.read.side_effect = [
            (True, blank_frame), 
            (True, line_frame),
            (True, blank_frame),
            (False, None) 
        ]

        results = structure_detector.analyze_structure_for_shots(self.video_path, self.shots, self.frame_step)
        
        self.assertEqual(len(results), 1)
        self.assertIn('edge_density', results[0])
        self.assertIn('straightness', results[0])
        # We expect some edges and straightness detection in the line frame
        self.assertGreaterEqual(results[0]['edge_density'], 0)
        self.assertGreaterEqual(results[0]['straightness'], 0)

    @patch('cv2.VideoCapture')
    def test_analyze_color_for_shots(self, mock_cap):
        mock_video = MagicMock()
        mock_cap.return_value = mock_video
        mock_video.isOpened.return_value = True
        mock_video.get.side_effect = lambda prop: 100 if prop in [3, 4] else 4 # 4 fps
        
        # Shot 0-1s -> start=1, end=3 -> frames 1, 2
        
        # Solid red frame
        red_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        red_frame[:, :] = [0, 0, 255] # BGR

        mock_video.read.side_effect = [
            (True, red_frame), 
            (True, red_frame),
            (False, None)
        ]

        results = color_detector.analyze_color_for_shots(self.video_path, self.shots, self.frame_step)

        self.assertEqual(len(results), 1)
        self.assertIn('avg_brightness', results[0])
        self.assertIn('avg_hue', results[0])
        self.assertIn('avg_saturation', results[0])
        self.assertIn('dominant_color', results[0])
        self.assertIn('color_palette', results[0])
        self.assertIn('avg_darkness', results[0])
        # Verify NO structure keys are returned
        self.assertNotIn('edge_density', results[0])
        self.assertNotIn('straightness', results[0])

    @patch('cv2.VideoCapture')
    @patch('cv2.calcOpticalFlowFarneback')
    def test_analyze_motion_for_shots(self, mock_optical_flow, mock_cap):
        mock_video = MagicMock()
        mock_cap.return_value = mock_video
        mock_video.isOpened.return_value = True
        mock_video.get.side_effect = lambda prop: 100 if prop in [3, 4] else 4
        
        # Two identical frames to test zero motion
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        # Motion detector init: reads frame (start-1). 
        # Then loop range(start, end). start=0*4=0, end=1*4=4. range(0, 4, 15) -> 0.
        # So it reads frame 0 again?
        # Let's adjust mock to return enough frames.
        mock_video.read.side_effect = [(True, frame)] * 10 
        
        # Mock flow output (zero motion)
        mock_flow = np.zeros((100, 100, 2), dtype=np.float32)
        mock_optical_flow.return_value = mock_flow

        results = motion_detector.analyze_motion_for_shots(self.video_path, self.shots, self.frame_step)

        self.assertEqual(len(results), 1)
        self.assertIn('avg_motion', results[0])
        self.assertAlmostEqual(results[0]['avg_motion'], 0.0)

    @patch('detectors.rhythm_detector.open_video')
    @patch('detectors.rhythm_detector.SceneManager')
    def test_detect_shots(self, mock_scene_manager_cls, mock_open_video):
        # Mock scene manager
        mock_manager = MagicMock()
        mock_scene_manager_cls.return_value = mock_manager
        
        # Mock returned scenes: List of (FrameTimecode, FrameTimecode)
        # We need to mock FrameTimecode objects
        mock_ft1_start = MagicMock(); mock_ft1_start.get_seconds.return_value = 0.0
        mock_ft1_end = MagicMock(); mock_ft1_end.get_seconds.return_value = 5.0
        
        mock_ft2_start = MagicMock(); mock_ft2_start.get_seconds.return_value = 5.0
        mock_ft2_end = MagicMock(); mock_ft2_end.get_seconds.return_value = 10.0
        
        mock_manager.get_scene_list.return_value = [
            (mock_ft1_start, mock_ft1_end),
            (mock_ft2_start, mock_ft2_end)
        ]

        shots = rhythm_detector.detect_shots(self.video_path)
        
        self.assertEqual(len(shots), 2)
        self.assertEqual(shots[0], (0.0, 5.0))
        self.assertEqual(shots[1], (5.0, 10.0))

    @patch('cv2.VideoCapture')
    @patch('cv2.imwrite')
    def test_extract_shot_keyframes(self, mock_imwrite, mock_cap):
        mock_video = MagicMock()
        mock_cap.return_value = mock_video
        mock_video.isOpened.return_value = True
        mock_video.get.side_effect = lambda prop: 100 if prop in [3, 4] else 24
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_video.read.return_value = (True, frame)

        with patch('os.makedirs'): # Don't actually create dirs
            paths = keyframe_detector.extract_shot_keyframes(self.video_path, self.shots, "dummy_out_dir")
        
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].startswith("dummy_out_dir"))
        mock_imwrite.assert_called_once()

    @patch('cv2.imread')
    @patch('cv2.CascadeClassifier')
    def test_analyze_shot_size(self, mock_cascade_cls, mock_imread):
        # Mock image
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        mock_imread.return_value = frame
        
        # Mock Cascade Classifier
        mock_cascade = MagicMock()
        mock_cascade_cls.return_value = mock_cascade
        
        # Mock detectMultiScale to return one big face (Close-up)
        # x, y, w, h. h=500 -> ratio 0.5 -> Close-up (>0.4)
        mock_cascade.detectMultiScale.return_value = [(100, 100, 400, 500)]

        results = shot_size_detector.analyze_shot_size(["dummy_path.jpg"])
        
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['shot_size_category'], 'Close-up')
        self.assertEqual(results[0]['detection_type'], 'frontal')

if __name__ == '__main__':
    unittest.main()
