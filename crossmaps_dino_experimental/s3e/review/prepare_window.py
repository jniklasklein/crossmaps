from fleet import ROVERS, FULL_WINDOW
import argparse, gzip, os, sys, tempfile, hashlib, subprocess, json, shutil, time
from pathlib import Path
from functools import lru_cache
import apsw, requests, numpy as np, cv2
from rosbags.typesys import Stores, get_typestore

ui = Path(__file__).resolve().parent
sys.path.insert(0, str(ui.parents[1]))
from s3e.prepare import Stereo

data = json.loads((ui / "catalog.json").read_text())
base = "https://huggingface.co/datasets/PengYu-Team/S3E/resolve/main/"
store = get_typestore(Stores.ROS2_HUMBLE)


def get(url, start=None, end=None):
    for attempt in range(3):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
            r = requests.get(
                url if start is None else url + f"?slice={start}-{end}",
                headers=headers,
                timeout=60,
                stream=True,
            )
            r.raise_for_status()
            if start is not None and (
                r.status_code != 206
                or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"
                )
            ):
                raise ValueError("invalid range reply")
            return r.content
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1)


def refs(d, folder):
    info = {}
    for alias, r in [("rover_a", "alpha"), ("rover_b", "bob"), ("rover_c", "carol")]:
        f = folder / f"{r}_gt.txt"
        b = get(base + d["path"] + "/" + f.name)
        if d["path"].startswith("S3Ev1"):
            f.write_bytes(b)
        else:
            f.with_suffix(".txt.gz").write_bytes(gzip.compress(b, compresslevel=2))
        try:
            import io

            a = np.loadtxt(io.BytesIO(b), ndmin=2)
            if (
                len(a) < 3
                or a.shape[1] < 4
                or not np.isfinite(a[:, :4]).all()
                or np.any(np.diff(a[:, 0]) <= 0)
            ):
                raise ValueError()
            ix = np.unique(np.linspace(0, len(a) - 1, min(250, len(a)), dtype=int))
            info[alias] = dict(
                count=len(a),
                seconds=round(a[-1, 0] - a[0, 0], 2),
                xy=np.round(a[ix, 1:3] - a[0, 1:3], 2).tolist(),
            )
        except ValueError:
            info[alias] = dict(count=len(b.strip().splitlines()), xy=[])
    (folder.parent / "reference-preview.json").write_text(json.dumps(info))
    (folder / "references.json").write_text(
        json.dumps(
            {
                alias: dict(
                    path=n + "_gt.txt", tracked_point_in_rectified_camera_m=[0, 0, 0]
                )
                for n, alias in ((name.lower(), rid) for name, rid in ROVERS.items())
            }
        )
    )


def prepare(d, root, cli, offset, frames, custom=False):
    name = d["path"].split("/")[-1]
    folder = root / name
    if custom:
        folder = folder / "windows" / (FULL_WINDOW if frames is None else f"{offset}-{frames}")
    inp = folder / "input"
    inp.mkdir(parents=True, exist_ok=True)
    if custom and (root / name / "reference-preview.json").exists():
        for f in (root / name / "input").glob("*gt.txt"):
            shutil.copyfile(f, inp / f.name)
        references = json.loads((root / name / "input/references.json").read_text())
        for robot, alias in ROVERS.items():
            references.setdefault(alias,dict(path=robot.lower()+"_gt.txt",tracked_point_in_rectified_camera_m=[0,0,0]))
        atomic_json(inp / "references.json",references)
    elif not (folder / "reference-preview.json").exists():
        refs(d, inp)
    if d["path"].startswith("S3Ev2") or (folder / "cache/manifest.json").exists():
        return
    work = folder / 'tmp-checkpoint'
    cache = work / 'rectified-cache'
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / 'robots.json').exists() or set(json.loads((cache / 'robots.json').read_text())) != set(ROVERS.values()):
        extract(d, name, inp, cache, offset, frames)
    else:
        print('Reusing extracted stereo pairs', flush=True)
    finish(name, cli, work, cache, folder)
    shutil.rmtree(work)


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def recover_indexes(folder):
    # A pair is committed after both index lines and all five images are written.
    paths = [folder / 'frames.tsv', folder / 'raw-index.tsv']
    lines = [p.read_bytes().splitlines(keepends=True) if p.exists() else [] for p in paths]
    count, last = 0, None
    for frame, raw in zip(*lines):
        if not frame.endswith(b'\n') or not raw.endswith(b'\n'):
            break
        fields = raw.split()
        if len(fields) != 3 or frame.split()[0] != fields[0]:
            raise ValueError(f'Inconsistent stereo index in {folder}')
        count, last = count + 1, int(fields[2])
    for path, rows in zip(paths, lines):
        if len(rows) > count:
            with path.open('r+b') as out:
                out.truncate(sum(map(len, rows[:count])))
    return count, last


def extract(d, name, inp, cache, offset, frames):
    url = base + d["path"] + "/" + name + ".db3"
    size = d["files"][name + ".db3"]
    # Keep the beginning of each bag in RAM; SQLite root/index pages elsewhere are range-read on demand.
    prefix = get(url, 0, min(size, 24 * 1024**2) - 1)

    block_size = 4 * 1024**2

    @lru_cache(12)
    def block(i):
        a = i * block_size
        return get(url, a, min(a + block_size, size) - 1)

    class File(apsw.VFSFile):
        def xFileSize(self):
            return size

        def xRead(self, n, at):
            out = prefix[at : at + n]
            while len(out) < n:
                pos = at + len(out)
                if pos >= size:
                    break
                out += block(pos // block_size)[
                    pos % block_size : pos % block_size + n - len(out)
                ]
            return out

    class Vfs(apsw.VFS):
        def xFullPathname(self, name):
            return os.path.abspath(name)

        def xOpen(self, name, flags):
            return File("", name, flags)

    v = Vfs("s3erange", "unix")
    robots = {}
    stereo = {}
    queue = {}
    counts = {}
    cursors = {}
    for n, alias in ROVERS.items():
        f = inp / (n.lower() + ".yaml")
        f.write_bytes(get(base + "S3Ev1/Calibration/" + f.name))
        st = Stereo(f)
        stereo[n] = st
        k = st.K.copy()
        k[:2] *= 0.5
        k[0, 2] -= 0.25
        k[1, 2] -= 0.25
        robots[alias] = dict(
            source=n,
            topics=[f"/{n}/{s}_camera/compressed" for s in ("left", "right")],
            K=k.tolist(),
            counts={},
            calibration_id=hashlib.sha256(f.read_bytes()).hexdigest(),
        )
        (cache / alias).mkdir(exist_ok=True)
        queue[n] = {}
        counts[n], cursors[n] = recover_indexes(cache / alias)
    with tempfile.NamedTemporaryFile() as temp:
        src = apsw.Connection(
            temp.name, flags=apsw.SQLITE_OPEN_READONLY, vfs="s3erange"
        )
        names = {
            i: n
            for i, n, _ in src.execute("select id,name,type from topics")
            if n.startswith(tuple("/"+robot+"/" for robot in ROVERS))
            and n.endswith("camera/compressed")
        }
        if len(names) != 2 * len(ROVERS):
            raise ValueError("Missing stereo camera topics for the three-rover setup")
        seen = set()
        first = src.execute(
            "select timestamp from messages order by id limit 1"
        ).fetchone()[0]
        window_start = first + offset * 10**9
        query = "select id,topic_id,timestamp from messages where timestamp>=? and timestamp<? order by timestamp"
        if frames is None:
            rows = src.execute("select id,topic_id,timestamp from messages order by timestamp")
        else:
            rows = src.execute(query, (window_start, window_start + (frames / 5 + 20) * 1e9))
        boundaries = {n: (src.execute("select timestamp from messages where id=?", (idx,)).fetchone()[0], idx)
                      for n, idx in cursors.items() if idx is not None}
        if boundaries and frames is not None:
            seen.update(names)
        for idx, topic, t in rows:
            if topic not in names:
                continue
            seen.add(topic)
            if frames is not None and len(seen) < len(names):
                continue
            _, n, side, _ = names[topic].split("/")
            side = side.split("_")[0]
            if (t, idx) <= boundaries.get(n, (-1,-1)) or (frames is not None and counts[n] >= frames):
                continue
            alias = ROVERS[n]
            blob = src.execute(
                "select data from messages where id=?", (idx,)
            ).fetchone()[0]
            msg = store.deserialize_cdr(blob, "sensor_msgs/msg/CompressedImage")
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            queue[n][side] = (stamp, msg.data)
            if len(queue[n]) < 2:
                continue
            (ts, left), (rs, right) = [queue[n][s] for s in ("left", "right")]
            if abs(ts - rs) > 25_000_000:
                continue
            ims = [cv2.imdecode(im, 1) for im in (left, right)]
            rgb, rgray, z = stereo[n].convert(ims)
            fd = cache / alias

            def save(suffix, img, scale, interp):
                img = cv2.resize(
                    img, None, fx=scale, fy=scale, interpolation=interp
                )
                if not cv2.imwrite(str(fd / (str(ts) + suffix)), img):
                    raise IOError("Cannot write sample")

            for s, im in zip(("left", "right"), ims):
                save("-raw-" + s + ".jpg", im, 0.375, cv2.INTER_AREA)
            save(".png", rgb, 0.5, cv2.INTER_AREA)
            save("-right.png", rgray, 0.5, cv2.INTER_AREA)
            save("-depth.png", z, 0.5, cv2.INTER_NEAREST)
            K = robots[alias]["K"]
            bf = stereo[n].bf
            with (fd / "frames.tsv").open("a") as f:
                print(
                    ts,
                    K[0][0],
                    K[1][1],
                    K[0][2],
                    K[1][2],
                    bf / stereo[n].K[0, 0],
                    file=f,
                )
            with (fd / "raw-index.tsv").open("a") as f:
                print(ts, rs, idx, file=f)
            counts[n] += 1
            queue[n].clear()
            if frames is not None and min(counts.values()) == frames:
                break
        src.close()
    v.unregister()
    del prefix
    for alias, m in robots.items():
        m["counts"]["paired"] = counts[m["source"]]
    if min(counts.values()) < 2:
        raise ValueError("Insufficient synchronized stereo in this interval")
    atomic_json(cache / "robots.json", robots)


def finish(name, cli, work, cache, folder):
    env = os.environ.copy()
    fw = cli.parents[1] / "Frameworks"
    if fw.is_dir():
        env.update(DYLD_LIBRARY_PATH=str(fw), DYLD_FRAMEWORK_PATH=str(fw))
    subprocess.run(
        [sys.executable, str(ui / "replay_stereo.py"), str(cli)],
        cwd=work,
        env=env,
        check=True,
    )
    m = json.loads((cache / "manifest.json").read_text())
    for r in m["observations"]:
        r["session_id"] = name
        png = cache / r["image"]
        jpg = png.with_suffix(".jpg")
        if png.exists() and not cv2.imwrite(
            str(jpg), cv2.imread(str(png)), [cv2.IMWRITE_JPEG_QUALITY, 94]
        ):
            raise IOError(jpg)
        if not jpg.is_file():
            raise IOError(jpg)
        png.unlink(missing_ok=True)
        r["image"] = str(jpg.relative_to(cache))
    m["raw_previews"] = True
    m["max_stereo_skew_ms"] = 25
    m[
        "rectified_color_encoding"
    ] = "JPEG quality 94; half resolution; unrectified preview JPEGs at 37.5%"
    atomic_json(cache / "manifest.json", m)
    for right_image in cache.glob("*/*-right.png"):
        right_image.unlink()
    cache.rename(folder / "cache")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Read a bounded S3E bag window via HTTP ranges and cache its RTAB-Map frontend outputs"
    )
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--path", choices=[d["path"] for d in data], required=True)
    p.add_argument("--offset", type=int, default=0)
    length = p.add_mutually_exclusive_group()
    length.add_argument("--full", action="store_true", help="Read stereo pairs through the end of the source bag")
    length.add_argument("--frames", type=int, default=12)
    p.add_argument("--custom", action="store_true")
    a = p.parse_args()
    if a.offset < 0 or a.frames < 2 or (a.full and (a.offset or not a.custom)):
        p.error("Invalid offset or frame count")
    prepare(
        next(d for d in data if d["path"] == a.path),
        a.library.resolve(),
        a.cli.resolve(),
        a.offset,
        None if a.full else a.frames,
        a.custom,
    )
