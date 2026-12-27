# The Amazing Race: a self-driving mini RC car

**Submitted by:** אמיר דעיבס, נעים סמארה  
**Course:** Introduction to Software Engineering, Ariel University, Ex4

**Problem.** A toy car with a WiFi camera stands on a paper track. Using only its video, a computer must
drive it around the track as many times as possible in one minute, without leaving the lane and without
human help.

**Scope.** Forward driving on a closed track with two borders and a dashed centre line. Built for our hand-drawn board,
whose map is known. Not in scope: reverse, obstacles, other cars.

**How it works.** `video frame -> position on the map -> lane centre -> wheel % and speed % -> car`, 25 times a second.
The laptop does the computing. The phone is the remote: start, stop, live picture.

## Race videos

One lap of the clean run, at real speed. Left: what the car sees, with the lane centre, wheel and speed. Right: from above.

<img src="docs/lap_pov.gif" height="250" alt="Car's view during one lap"> <img src="docs/lap_top.gif" height="250" alt="The same lap from above">

GitHub cannot play the full videos in the page. A click downloads the file.

| | 5.40 laps in 60 s, clean | 6.38 laps in 60 s, touched the border |
|---|---|---|
| Car's view: lane centre, wheel, speed | [video](results/5_laps_pov.mp4?raw=true) | [video](results/6_laps_pov.mp4?raw=true) |
| From above | [video](results/5_laps_top_view.mp4?raw=true) | [video](results/6_laps_top_view.mp4?raw=true) |
| Original camera video | [video](results/5_laps_original.mp4?raw=true) | |
| Time, frame, wheel, speed | [CSV](results/5_laps_commands.csv) | [CSV](results/6_laps_commands.csv) |

The map beside the car's view was added after the race, from the recording.
In the simulator, at 30 cm/s: [video](results/simulator_30cms.mp4?raw=true), 5.53 laps.

## Try it without a car

```bash
pip install -r requirements.txt
python app.py --sim
```
Open the address it prints, on the computer or on a phone in the same WiFi, and press **Start race**.

## Race on the pink board (100 x 70 cm)

**Result on the real car: 5.40 laps in 60 s without leaving the lane** ([details](docs/RESULTS.md)).

The program has a map of the board (`assets/board.png`, made from one photo). It matches every frame to the map, so it
knows where the car is to about a centimetre. A model of the car, fitted to its own recordings, is then used to
look 1.2 s ahead and pick the steering that stays closest to the planned line.

1. Install the requirements while you still have internet.
2. Turn on the car and connect the laptop to its WiFi (password: last 8 digits of the network name).
3. `python calibrate.py wheels`, car in your hand: left, right and forward must be correct.
4. `python app.py`, open http://localhost:8000 (or the phone address it prints). Track: **Pink board**.
5. Put the car on the dashed line at the beginning of the long straight, the board edge on its left.
6. First race at 14 cm/s. After a clean run, 24 cm/s.

The app also has a "Race mat" track for the printed mat. That one is experimental: it was not completed on the real car.

Every race is saved in `runs/`: `original.mp4`, `overlay.mp4` and `commands.csv` (time, frame, wheel, speed; one
row per video frame). Wheel: 0 = full left, 50 = straight, 100 = full right.

## Other commands

| Command | What it does |
|---|---|
| `python overlay_video.py video.mp4` | Marks the lane centre and controls on a recorded video |
| `python benchmark.py 24` | 9 simulated races at 24 cm/s with a changed car |
| `python motion_test.py` | Records circles and straight drives, to fit the car model |
| `python -m unittest discover tests` | Automatic tests |
| `python -m race.make_track photo.jpg name x,y x,y x,y x,y` | Turns a photo of a track into a simulator track |

## Files

`race/board.py` finds the car on the map, `race/pilot.py` looks ahead and chooses wheel and speed, `race/car.py` talks to
the car, `race/sim.py` is the simulator, `race/loop.py` connects them, `race/overlay.py` draws the yellow line,
`race/recorder.py` saves the run. `race/mat.py`, `race/vision.py` and `race/control.py` serve the printed mat and
unknown tracks. `race/config.py` holds the settings.

Documents: [requirements](docs/SRS.md), [simulator review](docs/SIMULATORS.md),
[testing and benchmark](docs/TESTING.md), [results](docs/RESULTS.md).

Car protocol from the course starting point: https://github.com/naomital/my-car-control
