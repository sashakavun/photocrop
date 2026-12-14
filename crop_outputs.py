"""Имена, публикация и возобновление записи результатов кадрирования."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


class OutputConflict(Exception):
    pass


@dataclass(frozen=True)
class Job:
    path: Path
    source: str
    name: str

    @classmethod
    def from_path(cls, path: Path, src: Path) -> Job:
        source = path.relative_to(src).as_posix()
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', path.stem)[:40].strip(' .') or 'photo'
        digest = hashlib.sha256(source.encode('utf-8')).hexdigest()
        return cls(path, source, f'{stem}--{digest}.jpg')


class OutputStore:
    def __init__(self, dst: Path, db: sqlite3.Connection):
        self.dst = dst
        self.db = db

    def prepare(self, files: list[Path], src: Path, overwrite: bool) -> list[Job]:
        jobs = []
        targets = {}
        for path in files:
            job = Job.from_path(path, src)
            row = self.db.execute(
                'SELECT source, status, output FROM outputs WHERE name = ?', (job.name,)
            ).fetchone()
            if row and row[0] != job.source:
                raise OutputConflict(f'имя {job.name} уже принадлежит {row[0]}, исходник: {job.source}')

            for subdir in ('', '_review', '_debug'):
                target = self.dst / subdir / job.name
                key = target.resolve().as_posix().casefold()
                if key in targets:
                    other, other_source = targets[key]
                    raise OutputConflict(f'совпадают выходные пути: {other} ({other_source}) '
                                         f'и {target} ({job.source})')
                targets[key] = target, job.source
                if os.path.lexists(target) and (row is None or not target.is_file() or target.is_symlink()):
                    raise OutputConflict(f'выходной путь уже занят: {target} (исходник: {job.source})')

            if not overwrite and row and row[1] in ('ok', 'review') and row[2]:
                if (self.dst / row[2]).is_file():
                    continue
            jobs.append(job)

        # Фиксируем владельцев имён и незавершённые задания до запуска воркеров.
        with self.db:
            self.db.executemany(
                "INSERT INTO outputs (name, source, status) VALUES (?, ?, 'pending') "
                "ON CONFLICT(name) DO UPDATE SET status = 'pending'",
                [(job.name, job.source) for job in jobs],
            )
        return jobs

    @contextmanager
    def stage_directory(self):
        with TemporaryDirectory(prefix='stage-', dir=self.dst / '.photocrop') as directory:
            stage = Path(directory)
            with self.db:
                self.db.execute('INSERT INTO staging (name) VALUES (?)', (stage.name,))
            yield stage
        with self.db:
            self.db.execute('DELETE FROM staging WHERE name = ?', (stage.name,))

    def publish(self, job: Job, status: str, stage: Path, debug: bool) -> str:
        if status == 'error':
            with self.db:
                self.db.execute("UPDATE outputs SET status = 'error' WHERE name = ?", (job.name,))
            return ''
        if status not in ('ok', 'review', 'no_face'):
            raise ValueError(f'неизвестный статус результата: {status}')

        output = ''
        ready = self.dst / job.name
        review = self.dst / '_review' / job.name
        debug_path = self.dst / '_debug' / job.name
        stale = [ready, review, debug_path]
        if status in ('ok', 'review'):
            target = review if status == 'review' else ready
            target.parent.mkdir(parents=True, exist_ok=True)
            if debug:
                debug_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / '_debug' / job.name, debug_path)
                stale.remove(debug_path)
            os.replace(stage / job.name, target)
            stale.remove(target)
            output = target.relative_to(self.dst).as_posix()

        for path in stale:
            path.unlink(missing_ok=True)
        with self.db:
            self.db.execute(
                'UPDATE outputs SET status = ?, output = ? WHERE name = ?', (status, output, job.name)
            )
        return output


@contextmanager
def open_output_store(dst: Path):
    state = dst / '.photocrop'
    state.mkdir(exist_ok=True)
    # Блокируем каталог назначения между запусками CLI. ОС снимет блокировку при выходе.
    with (state / 'lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OutputConflict(f'не удалось заблокировать {dst}: {exc}') from exc

        with closing(sqlite3.connect(state / 'outputs.sqlite3')) as db:
            db.execute(
                'CREATE TABLE IF NOT EXISTS outputs ('
                'name TEXT PRIMARY KEY COLLATE NOCASE, source TEXT NOT NULL, '
                "status TEXT NOT NULL, output TEXT NOT NULL DEFAULT '')"
            )
            db.execute('CREATE TABLE IF NOT EXISTS staging (name TEXT PRIMARY KEY)')
            # Удаляем только временные каталоги, зарегистрированные предыдущим запуском.
            for (name,) in db.execute('SELECT name FROM staging'):
                stage = state / name
                if re.fullmatch(r'stage-[a-z0-9_]+', name) and stage.is_dir() and not stage.is_symlink():
                    shutil.rmtree(stage)
            with db:
                db.execute('DELETE FROM staging')
            yield OutputStore(dst, db)
