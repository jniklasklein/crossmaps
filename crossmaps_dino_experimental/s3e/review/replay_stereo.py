from pathlib import Path
import numpy as np, subprocess, sys, json, sqlite3, time
from bisect import bisect_left

root = Path.cwd()
cache = root / "rectified-cache"
cli = Path(sys.argv[1]).resolve()
robots = json.loads((cache / "robots.json").read_text())
obs = []
for robot, meta in robots.items():
    checkpoint = root / (robot + "-poses.json")
    if checkpoint.is_file():
        obs.extend(json.loads(checkpoint.read_text()))
        print(robot, 'reused pose checkpoint', flush=True)
        continue
    start = len(obs)
    folder = cache / robot
    kit = root / f"kit-{robot}"
    kit.mkdir(exist_ok=True)
    for name in ["image_0", "image_1"]:
        (kit / name).mkdir(exist_ok=True)
    stamps = []
    for i, line in enumerate((folder / "frames.tsv").read_text().splitlines()):
        ts, *pars = line.split()
        stamps.append(int(ts))
        for sub, src in [
            ("image_0", folder / (ts + ".png")),
            ("image_1", folder / (ts + "-right.png")),
        ]:
            dst = kit / sub / f"{i:06}.png"
            if not dst.exists():
                dst.symlink_to(src)
    k = np.array(meta["K"])
    baseline = float(pars[-1])
    with (kit / "calib.txt").open("w") as f:
        for i in range(4):
            p = np.column_stack((k, [-k[0, 0] * baseline * (i % 2), 0, 0]))
            print(f"P{i}:", *p.flat, file=f)
    (kit / "times.txt").write_text(
        "".join(f"{t//10**9}.{t%10**9:09d}\n" for t in stamps)
    )
    # This database is private scratch for one rover; inputs survive retries.
    for suffix in ("", "-journal", "-wal", "-shm"):
        (kit / ("rtabmap.db" + suffix)).unlink(missing_ok=True)
    if (kit / "replay.log").exists():
        (kit / "replay.log").rename(kit / f"replay-{time.time_ns()}.log")
    with (kit / "replay.log").open("w") as log:
        subprocess.run(
            [
                cli,
                "--Mem/BinDataKept",
                "false",
                "--Rtabmap/DetectionRate",
                "0",
                "--RGBD/LinearUpdate",
                "0",
                "--RGBD/AngularUpdate",
                "0",
                str(kit),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    db = sqlite3.connect(kit / "rtabmap.db")
    rows = db.execute("SELECT stamp,pose FROM Node WHERE id>0 ORDER BY id").fetchall()
    db.close()
    if not rows:
        raise ValueError(f"No odometry poses for {robot}")
    optical = np.eye(4)
    optical[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    for seq, (stamp, buf) in enumerate(rows):
        i = bisect_left(stamps, round(stamp * 1e9))
        ts = min(stamps[max(0,i-1):i+1], key=lambda x: abs(x / 1e9 - stamp))
        assert abs(ts / 1e9 - stamp) < 1e-5
        T = np.eye(4)
        T[:3] = np.frombuffer(buf, np.float32).reshape(3, 4)
        obs.append(
            dict(
                robot_id=robot,
                session_id="stereo_replay",
                seq=seq,
                stamp_ns=ts,
                rgb_stamp_ns=ts,
                image=f"{robot}/{ts}.png",
                depth=f"{robot}/{ts}-depth.png",
                depth_scale=0.001,
                depth_registration="registered",
                K=meta["K"],
                calibration_id=meta["calibration_id"],
                T_local_camera=(T @ optical).tolist(),
            )
        )
    tmp = checkpoint.with_suffix('.tmp')
    tmp.write_text(json.dumps(obs[start:]))
    tmp.replace(checkpoint)
    (kit / "rtabmap.db").unlink()
    print(robot, len(stamps), len(rows), flush=True)
(cache / "manifest.json").write_text(
    json.dumps(
        dict(
            schema="crossmaps_rgbd_slice_v1",
            pose_source="estimated_odometry",
            local_frame="RTAB-Map Node.pose (odometry) times optical rotation",
            robots=robots,
            observations=obs,
        )
    )
)
