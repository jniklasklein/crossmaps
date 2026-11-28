"""Request a graceful shutdown of the simulator belonging to THIS checkout.

Never send a signal to a PID read from disk. A live supervisor holds a flock
and watches a one-run random token; stale requests cannot stop later runs.
"""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import re
import secrets
import signal
import threading
import time


def _token(lock):
    lock.seek(0)
    value = lock.read(64).strip()
    return value if re.fullmatch('[0-9a-f]{32}', value) else None


def _unlocked(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    fcntl.flock(lock, fcntl.LOCK_UN)
    return True


@contextmanager
def owner(runtime, interrupt=None):
    runtime.mkdir(exist_ok=True)
    with (runtime / 'simulator.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('A simulation is already running in this checkout. Use stop-simulation.command.') from exc
        token = secrets.token_hex(16)
        lock.seek(0); lock.truncate(); lock.write(token); lock.flush()
        request = runtime / ('stop-' + token)
        done = threading.Event()
        def watch():
            while not done.wait(.15):
                if request.is_file():
                    # Deliver a real SIGINT to OUR OWN process, including while
                    # waiting for startup commands. run.py cleans up its children.
                    if interrupt:
                        interrupt()
                    else:
                        import os
                        os.kill(os.getpid(), signal.SIGINT)
                    return
        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(1)
            request.unlink(missing_ok=True)
            lock.seek(0); lock.truncate(); lock.flush()


def stop(runtime, timeout=35.):
    path = runtime / 'simulator.lock'
    try:
        lock = path.open('r')
    except FileNotFoundError:
        return 'No simulation is running.'
    with lock:
        if _unlocked(lock):
            return 'No simulation is running.'
        token = _token(lock)
        if not token:
            raise RuntimeError('No current stop token. For an older launcher, use Ctrl-C in its terminal.')
        (runtime / ('stop-' + token)).touch()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _unlocked(lock) or _token(lock) != token:
                return 'Simulation stopped. Recordings were kept.'
            time.sleep(.15)
    raise RuntimeError('Stop requested, but cleanup has not yet finished. Check the launcher terminal.')


if __name__ == '__main__':
    try:
        print(stop(Path(__file__).resolve().parent / '.runtime'))
    except (RuntimeError, OSError) as error:
        raise SystemExit(str(error))
