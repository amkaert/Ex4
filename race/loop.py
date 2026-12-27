"""The control loops, used unchanged by the simulator and by the real car."""
from .board import BoardCamera, BoardTracker
from .mat import fit_camera, camera_for, MatDriver, MatMap, MatTracker
from .control import Driver
from .overlay import draw
from .pilot import Pilot
from .vision import LaneFinder


def race(car, seconds=60.0, recorder=None, on_frame=None, cfg=None, stop=lambda: False, lines="dark", cam=None):
    """frame -> lane -> wheel, speed -> car, until time is up. Returns a small summary."""
    finder, driver = None, Driver(cfg)
    finder = LaneFinder(cam, lines=lines, axle_back=driver.cfg.axle_back)
    t0 = None
    n = seen = 0
    ended = "time"
    try:
        while True:
            got = car.read()
            if got is None:
                ended = "video lost"
                break
            t, frame = got
            if t0 is None:
                t0 = prev = t
            if t - t0 >= seconds:
                break
            if stop():
                ended = "stopped"
                break
            lane = finder.find(frame, driver.motion(prev, t))
            prev = t
            wheel, speed = driver.step(lane, t)
            car.drive(wheel, speed)
            n += 1
            seen += lane is not None and lane.conf >= driver.cfg.min_conf
            if recorder or on_frame:
                img = draw(frame, finder, lane, wheel, speed, f"{t - t0:4.1f} s")
                if recorder:
                    recorder.add(t - t0, frame, img, wheel, speed)
                if on_frame:
                    on_frame(img, wheel, speed, t - t0)
            if car.name == "sim" and car.off_track:
                ended = "left the lane"
                break
    finally:
        car.drive(50, 0)
    return {"frames": n, "lane_seen": seen / max(n, 1), "ended": ended,
            "seconds": round(t - t0, 1) if t0 is not None else 0}


def race_mat(car, seconds=60.0, recorder=None, on_frame=None, top=25.0, reverse=False, cut=0.24,
             stop=lambda: False, camera=None, learned=None, steer_trim=0.0, max_steer=None, say=lambda text: None):
    """Race on the printed mat. The car must stand on the mat, on the road, facing the race direction.
    Returns (summary, camera, learned) so the next race starts smarter."""
    mat = MatMap(reverse=reverse, cut=cut)
    frames = []
    for _ in range(12):
        got = car.read()
        if got is None:
            raise ConnectionError("no video from the car")
        frames.append(got[1])
    say("Finding the car on the map")
    quality = 0.0
    if camera:
        cam, cfg = camera_for(**camera)
        pose, quality = MatTracker(mat, cam, cfg.axle_back).locate(frames[-1], mat.start_area())
    if quality < 0.62:
        q, camera, poses = fit_camera(frames[-2:], mat, mat.start_area())
        pose = poses[-1]
        if q < 0.45:
            raise RuntimeError(f"cannot find the car on the mat (match {q:.2f}). "
                               "Put it on the start line, on the road, facing the arrows")
        cam, cfg = camera_for(**camera)
        quality = q
    cfg.speed_max, cfg.speed_min, cfg.steer_trim = top, top * 0.72, steer_trim
    cfg.max_steer_deg = max_steer or cfg.max_steer_deg
    driver = MatDriver(mat, cam, cfg)
    driver.start_pose = pose
    if learned:
        driver.remember(learned)
    say(f"Racing (match {quality:.2f})")
    out, learned = _drive(car, driver, seconds, recorder, on_frame, stop, learned)
    return out, camera, learned


def race_board(car, seconds=60.0, recorder=None, on_frame=None, top=20.0, reverse=True, stop=lambda: False,
               learned=None, say=lambda text: None):
    """Race on the drawn board (assets/board.png). The car stands on the long straight."""
    mat, cam = MatMap("assets/board", reverse=reverse), BoardCamera()
    tracker = BoardTracker(mat, cam, 0.0)
    say("Finding the car on the map")
    frame = None
    for _ in range(12):
        got = car.read()
        if got is None:
            raise ConnectionError("no video from the car")
        frame = got[1]
    pose, quality = tracker.locate(frame, mat.start_area())
    if quality < 0.45:
        raise RuntimeError(f"cannot find the car on the board (match {quality:.2f}). Put it on the long straight, "
                           "on the dashed line, and add light")
    driver = Pilot(mat, cam, tracker, speed=top)
    driver.start_pose = pose
    if learned:
        driver.remember(learned)
    say(f"Racing (match {quality:.2f})")
    return _drive(car, driver, seconds, recorder, on_frame, stop, learned)


def _drive(car, driver, seconds, recorder, on_frame, stop, learned):
    for _ in range(60):                     # drop the frames that piled up while thinking
        if car.name == "sim" or getattr(car, "count", 0) <= getattr(car, "seen", 0):
            break
        car.read()
    t0, n, seen, lost_at, ended, outside = None, 0, 0, None, "time", 0
    try:
        while True:
            got = car.read()
            if got is None:
                ended = "video lost"
                break
            t, frame = got
            t0 = t if t0 is None else t0
            if t - t0 >= seconds:
                break
            if stop():
                ended = "stopped"
                break
            lane, wheel, speed = driver.step(frame, t)
            car.drive(wheel, speed)
            n += 1
            seen += lane.conf >= 0.4
            if recorder or on_frame:
                try:
                    img = draw(frame, driver, lane, wheel, speed, f"{t - t0:4.1f} s  lap {max(driver.laps, 0):.1f}")
                except Exception:           # a drawing problem must never stop a race
                    img = frame
                if recorder:
                    recorder.add(t - t0, frame, img, wheel, speed)
                if on_frame:
                    on_frame(img, wheel, speed, t - t0, driver.laps)
            outside = outside + 1 if driver.mat.board and driver.lane_off > 0.60 and lane.conf > 0.3 else 0
            if outside > 6:
                ended = "left the lane"
                break
            lost_at = None if lane.conf >= 0.35 else (lost_at or t)
            if lost_at and t - lost_at > 4:
                ended = "lost"
                break
            if car.name == "sim" and car.off_track:
                ended = "left the lane"
                break
    finally:
        car.drive(50, 0)
    out = {"frames": n, "lane_seen": seen / max(n, 1), "ended": ended, "laps": round(driver.laps, 2), "delay": round(getattr(driver, "delay", 0), 2),
           "seconds": round(t - t0, 1) if t0 is not None else 0}
    good = out["lane_seen"] > 0.7 and driver.laps > 0.25
    return out, driver.learned() if good else learned
