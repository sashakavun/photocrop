import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portrait_crop as cropper
from crop_outputs import Job


class PortraitGeometryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.job = Job.from_path(self.root / 'portrait.jpg', self.root)

    def crop(self, size, detections, *args):
        config = cropper.parse_args([str(self.root), str(self.root / 'out'), '--debug', *args])
        config.stage = self.root
        rgb = np.full((size, size, 3), 127, dtype=np.uint8)
        with ExitStack() as stack:
            stack.enter_context(patch.object(cropper, '_CFG', config))
            detector = stack.enter_context(patch.object(cropper, '_DET'))
            stack.enter_context(patch.object(cropper, 'load_rgb', return_value=rgb))
            debug = stack.enter_context(patch.object(cropper, 'save_debug'))
            detector.detect.side_effect = detections
            result = cropper.process(self.job)
            self.assertTrue(debug.called, result)
            image, faces, chosen, box, _ = debug.call_args.args
        self.assertTrue((config.stage / self.job.name).is_file())
        return result, image is rgb, faces, chosen, box

    def test_face_truncated_by_final_crop_requires_review(self):
        face = cropper.Face(260, 350, 100, 120, .9, eyes=((280., 390.), (340., 390.)))
        result, _, _, _, box = self.crop(700, [[face]], '--width', '300', '--height', '400', '--eye-line', '0.9')
        self.assertLess(box[1] + box[3], face.y + face.h)
        self.assertEqual(result.status, 'review')
        self.assertIn('окно кадра обрезает выбранное лицо', result.notes)

    def test_filled_rotation_edge_requires_review_and_debug_uses_rotated_faces(self):
        before = cropper.Face(115, 40, 60, 75, .9, eyes=((130., 67.), (160., 76.)))
        after = cropper.Face(115, 43, 62, 70, .9, eyes=((129., 71.5), (161., 71.5)))
        result, original, faces, chosen, _ = self.crop(400, [[before], [after]], '--width', '150', '--height', '200')
        self.assertFalse(original)
        self.assertEqual(result.status, 'review')
        self.assertGreater(result.rotation, 0.)
        self.assertIn('после выравнивания окно захватывает заполненную кромку', result.notes)
        self.assertEqual(faces, [after])
        self.assertIs(chosen, after)

    def test_unmatched_face_keeps_image_and_debug_in_original_coordinates(self):
        before = cropper.Face(115, 40, 60, 75, .9, eyes=((130., 67.), (160., 76.)))
        other = cropper.Face(285, 90, 62, 70, .9, eyes=((299., 122.), (331., 122.)))
        for candidates in ([], [other]):
            with self.subTest(candidates=candidates):
                result, original, faces, chosen, _ = self.crop(
                    400, [[before], candidates], '--width', '150', '--height', '200'
                )
                self.assertTrue(original)
                self.assertEqual(result.status, 'review')
                self.assertEqual(result.rotation, 0.)
                self.assertEqual(faces, [before])
                self.assertIs(chosen, before)

    def test_rotation_keeps_ok_status_when_crop_is_inside_source(self):
        before = cropper.Face(205, 200, 60, 75, .9, eyes=((215., 224.), (245., 233.)))
        after = cropper.Face(203, 198, 64, 76, .9, eyes=((214., 228.5), (246., 228.5)))
        result, original, faces, chosen, _ = self.crop(480, [[before], [after]], '--width', '150', '--height', '200')
        self.assertFalse(original)
        self.assertEqual(result.status, 'ok')
        self.assertGreater(result.rotation, 0.)
        self.assertEqual(faces, [after])
        self.assertIs(chosen, after)


if __name__ == '__main__':
    unittest.main()
