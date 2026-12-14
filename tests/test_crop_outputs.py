import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crop_outputs import Job, OutputConflict, open_output_store


class CropOutputsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.src = root / 'photos'
        self.dst = root / 'out'
        self.dst.mkdir()
        self.photo = self.src / 'one' / 'portrait.jpg'

    def publish(self, store, job, status, data=b'jpeg', debug=False):
        with store.stage_directory() as stage:
            if status in ('ok', 'review'):
                (stage / job.name).write_bytes(data)
                if debug:
                    debug_dir = stage / '_debug'
                    debug_dir.mkdir()
                    (debug_dir / job.name).write_bytes(b'debug')
            return store.publish(job, status, stage, debug)

    def test_names_are_stable_across_recursive_and_incremental_batches(self):
        other = self.src / 'two' / 'portrait.jpg'
        new_format = self.photo.with_suffix('.png')
        with open_output_store(self.dst) as store:
            (first,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, first, 'ok', b'first')
            added = store.prepare([self.photo, other, new_format], self.src, overwrite=False)
            self.assertEqual([job.source for job in added], ['two/portrait.jpg', 'one/portrait.png'])
            self.assertEqual(len({first.name, *(job.name for job in added)}), 3)
            self.assertEqual((self.dst / first.name).read_bytes(), b'first')

    def test_separate_source_roots_can_share_destination(self):
        other_root = self.src.with_name('other-photos')
        other = other_root / self.photo.relative_to(self.src)
        with open_output_store(self.dst) as store:
            (first,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, first, 'ok', b'first')
            (second,) = store.prepare([other], other_root, overwrite=False)
            self.assertEqual(second.source, first.source)
            self.assertNotEqual(second.name, first.name)
            self.publish(store, second, 'ok', b'second')
            store.prepare([other], other_root, overwrite=True)
            self.publish(store, second, 'no_face')
            self.assertEqual((self.dst / first.name).read_bytes(), b'first')
            self.assertFalse((self.dst / second.name).exists())

    def test_unqualified_legacy_result_is_left_in_place(self):
        source = self.photo.relative_to(self.src).as_posix()
        old_digest = hashlib.sha256(source.encode()).hexdigest()
        old_name = f'{self.photo.stem}--{old_digest}.jpg'
        legacy = self.dst / old_name
        legacy.write_bytes(b'old crop')
        with open_output_store(self.dst) as store:
            with store.db:
                store.db.execute('INSERT INTO outputs VALUES (?, ?, ?, ?)',
                                 (old_name, source, 'ok', old_name))
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, job, 'ok', b'new crop')
            self.assertEqual((self.dst / job.name).read_bytes(), b'new crop')
        self.assertEqual(legacy.read_bytes(), b'old crop')

    def test_overwrite_transitions_remove_only_previous_managed_outputs(self):
        legacy = self.dst / 'portrait.jpg'
        legacy.write_bytes(b'legacy')
        with open_output_store(self.dst) as store:
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            ready = self.dst / job.name
            review = self.dst / '_review' / job.name
            debug = self.dst / '_debug' / job.name
            self.publish(store, job, 'ok', b'first', debug=True)
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [])
            store.prepare([self.photo], self.src, overwrite=True)
            self.publish(store, job, 'review', b'second', debug=True)
            self.assertFalse(ready.exists())
            self.assertEqual(review.read_bytes(), b'second')
            store.prepare([self.photo], self.src, overwrite=True)
            self.publish(store, job, 'ok', b'third', debug=True)
            self.assertEqual(ready.read_bytes(), b'third')
            self.assertFalse(review.exists())
            store.prepare([self.photo], self.src, overwrite=True)
            self.publish(store, job, 'no_face')
            self.assertFalse(ready.exists())
            self.assertFalse(review.exists())
            self.assertFalse(debug.exists())
            self.assertEqual(legacy.read_bytes(), b'legacy')
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [job])

    def test_worker_error_and_failed_rename_preserve_previous_jpeg(self):
        with open_output_store(self.dst) as store:
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, job, 'ok', b'previous')
            ready = self.dst / job.name
            store.prepare([self.photo], self.src, overwrite=True)
            self.publish(store, job, 'error')
            self.assertEqual(ready.read_bytes(), b'previous')
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [job])
            with patch('crop_outputs.os.replace', side_effect=OSError('disk write failed')):
                with self.assertRaises(OSError):
                    self.publish(store, job, 'ok', b'replacement')
            self.assertEqual(ready.read_bytes(), b'previous')
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [job])

    def test_reopening_after_interruption_retries_publication_and_cleanup(self):
        with open_output_store(self.dst) as store:
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, job, 'ok', b'previous')
            store.prepare([self.photo], self.src, overwrite=True)
            ready = self.dst / job.name
            review = self.dst / '_review' / job.name
            unlink = Path.unlink

            def interrupted(path, *args, **kwargs):
                if path == ready:
                    raise KeyboardInterrupt
                return unlink(path, *args, **kwargs)

            with patch.object(Path, 'unlink', interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    self.publish(store, job, 'review', b'replacement')
            self.assertTrue(ready.is_file())
            self.assertTrue(review.is_file())

        with open_output_store(self.dst) as store:
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [job])
            self.publish(store, job, 'review', b'replacement')
            self.assertFalse(ready.exists())
            self.assertEqual(review.read_bytes(), b'replacement')
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [])

    def test_foreign_output_aborts_preflight_before_reserving_jobs(self):
        other = self.src / 'two' / 'portrait.jpg'
        name = Job.from_path(other, self.src).name
        occupied = self.dst / name
        occupied.write_bytes(b'user file')
        with open_output_store(self.dst) as store:
            with self.assertRaisesRegex(OutputConflict, 'two/portrait.jpg'):
                store.prepare([self.photo, other], self.src, overwrite=True)
            self.assertEqual(store.db.execute('SELECT count(*) FROM outputs').fetchone(), (0,))
        self.assertEqual(occupied.read_bytes(), b'user file')

    def test_registered_source_does_not_own_other_jpegs(self):
        with open_output_store(self.dst) as store:
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, job, 'review', b'generated crop')
            foreign = self.dst / job.name
            foreign.write_bytes(b'user file')
            with self.assertRaises(OutputConflict):
                store.prepare([self.photo], self.src, overwrite=True)
            self.assertEqual(foreign.read_bytes(), b'user file')
            self.assertEqual((self.dst / '_review' / job.name).read_bytes(), b'generated crop')

    def test_manually_replaced_artifact_is_not_overwritten(self):
        with open_output_store(self.dst) as store:
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            output = self.dst / self.publish(store, job, 'ok')
            output.write_bytes(b'user edit')
            with self.assertRaises(OutputConflict):
                store.prepare([self.photo], self.src, overwrite=True)
            self.assertEqual(output.read_bytes(), b'user edit')

    def test_resume_recognizes_jpeg_moved_before_confirmation(self):
        replace = os.replace

        def interrupted(source, target):
            replace(source, target)
            raise KeyboardInterrupt

        with open_output_store(self.dst) as store:
            (job,) = store.prepare([self.photo], self.src, overwrite=False)
            self.publish(store, job, 'ok', b'previous')
            store.prepare([self.photo], self.src, overwrite=True)
            with patch('crop_outputs.os.replace', side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    self.publish(store, job, 'review', b'replacement')
        with open_output_store(self.dst) as store:
            self.assertEqual(store.prepare([self.photo], self.src, overwrite=False), [job])
            self.publish(store, job, 'review', b'resumed')
            self.assertFalse((self.dst / job.name).exists())
            self.assertEqual((self.dst / '_review' / job.name).read_bytes(), b'resumed')

    @unittest.skipIf(os.name == 'nt', 'создание symlink может требовать привилегий в Windows')
    def test_aliased_output_directories_conflict(self):
        (self.dst / '_review').symlink_to(self.dst, target_is_directory=True)
        with open_output_store(self.dst) as store:
            with self.assertRaises(OutputConflict):
                store.prepare([self.photo], self.src, overwrite=False)

    def test_a_second_writer_cannot_open_the_same_output_store(self):
        with open_output_store(self.dst):
            with self.assertRaises(OutputConflict):
                with open_output_store(self.dst):
                    self.fail('второй писатель получил доступ к DST')
        with open_output_store(self.dst):
            pass


if __name__ == '__main__':
    unittest.main()
