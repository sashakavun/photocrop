"""Имена, публикация и возобновление записи результатов кадрирования."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import stat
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
    owner: str

    @classmethod
    def from_path(cls, path: Path, src: Path) -> Job:
        source = path.relative_to(src).as_posix()
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', path.stem)[:40].strip(' .') or 'photo'
        root = Path(os.path.normcase(str(src.resolve())))
        digest = hashlib.sha256(os.fsencode(root) + b'\0' + os.fsencode(source)).hexdigest()
        return cls(path, source, f'{stem}--{digest}.jpg', (root / source).as_posix())


def file_identity(path: Path) -> str | None:
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return f'{stat.S_IFMT(info.st_mode)}:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}'


class OutputStore:
    def __init__(self, dst: Path, db: sqlite3.Connection):
        self.dst = dst
        self.db = db

    def _artifacts(self, job: Job):
        return {
            path: (current, incoming)
            for path, current, incoming in self.db.execute(
                'SELECT path, current, incoming FROM artifacts WHERE name = ?', (job.name,)
            )
        }

    def _check_path(self, job: Job, relative: str, artifacts) -> str | None:
        target = self.dst / relative
        identity = file_identity(target)
        if identity is not None and identity not in artifacts.get(relative, ()):
            raise OutputConflict(f'выходной путь уже занят: {target} (исходник: {job.source})')
        return identity

    def prepare(self, files: list[Path], src: Path, overwrite: bool) -> list[Job]:
        jobs = []
        targets = {}
        for path in files:
            job = Job.from_path(path, src)
            row = self.db.execute(
                'SELECT source, status, output FROM outputs WHERE name = ?', (job.name,)
            ).fetchone()
            if row and row[0] != job.owner:
                raise OutputConflict(f'имя {job.name} уже принадлежит {row[0]}, исходник: {job.source}')

            artifacts = self._artifacts(job)
            existing = set()
            for subdir in ('', '_review', '_debug'):
                target = self.dst / subdir / job.name
                key = target.resolve().as_posix().casefold()
                if key in targets:
                    other, other_source = targets[key]
                    raise OutputConflict(f'совпадают выходные пути: {other} ({other_source}) '
                                         f'и {target} ({job.source})')
                targets[key] = target, job.source
                relative = target.relative_to(self.dst).as_posix()
                if self._check_path(job, relative, artifacts) is not None:
                    existing.add(relative)

            if not overwrite and row and row[1] in ('ok', 'review') and row[2] in existing:
                continue
            jobs.append(job)

        # Фиксируем владельцев имён и незавершённые задания до запуска воркеров.
        with self.db:
            self.db.executemany(
                "INSERT INTO outputs (name, source, status) VALUES (?, ?, 'pending') "
                "ON CONFLICT(name) DO UPDATE SET status = 'pending'",
                [(job.name, job.owner) for job in jobs],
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

    def _replace(self, job: Job, staged: Path, relative: str, artifacts):
        target = self.dst / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        previous = self._check_path(job, relative, artifacts)
        new = file_identity(staged)
        if new is None:
            raise FileNotFoundError(f'временный файл отсутствует: {staged}')
        # После сбоя в os.replace обе записанные версии распознаются по идентификатору файла.
        with self.db:
            self.db.execute(
                'INSERT INTO artifacts (name, path, current, incoming) VALUES (?, ?, ?, ?) '
                'ON CONFLICT(name, path) DO UPDATE SET current = excluded.current, incoming = excluded.incoming',
                (job.name, relative, previous, new),
            )
        os.replace(staged, target)
        with self.db:
            self.db.execute(
                'UPDATE artifacts SET current = incoming, incoming = NULL WHERE name = ? AND path = ?',
                (job.name, relative),
            )

    def publish(self, job: Job, status: str, stage: Path, debug: bool) -> str:
        if status == 'error':
            with self.db:
                self.db.execute("UPDATE outputs SET status = 'error' WHERE name = ?", (job.name,))
            return ''
        if status not in ('ok', 'review', 'no_face'):
            raise ValueError(f'неизвестный статус результата: {status}')

        output = ''
        kept = set()
        artifacts = self._artifacts(job)
        if status in ('ok', 'review'):
            output = f'_review/{job.name}' if status == 'review' else job.name
            if debug:
                debug_path = f'_debug/{job.name}'
                self._replace(job, stage / debug_path, debug_path, artifacts)
                kept.add(debug_path)
            self._replace(job, stage / job.name, output, artifacts)
            kept.add(output)

        stale = artifacts.keys() - kept
        for relative in stale:
            if self._check_path(job, relative, artifacts) is not None:
                (self.dst / relative).unlink(missing_ok=True)
        with self.db:
            self.db.executemany('DELETE FROM artifacts WHERE name = ? AND path = ?',
                                [(job.name, relative) for relative in stale])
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
            db.execute(
                'CREATE TABLE IF NOT EXISTS artifacts (name TEXT COLLATE NOCASE NOT NULL, '
                'path TEXT NOT NULL, current TEXT, incoming TEXT, PRIMARY KEY (name, path))'
            )
            # Удаляем только временные каталоги, зарегистрированные предыдущим запуском.
            for (name,) in db.execute('SELECT name FROM staging'):
                stage = state / name
                if re.fullmatch(r'stage-[a-z0-9_]+', name) and stage.is_dir() and not stage.is_symlink():
                    shutil.rmtree(stage)
            with db:
                db.execute('DELETE FROM staging')
            yield OutputStore(dst, db)
