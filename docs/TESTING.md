# Tuning, benchmark and testing strategy

**Training mechanism.** There is no neural network. "Training" is fitting a model of the car to its own recordings:
the program replays a run, compares the predicted turns and distances with those seen in the video, and adjusts the
values until they agree. They are kept in `CAR` in `race/pilot.py`. While driving, the pilot goes on correcting motor
strength, steering centre and video delay, and saves them in `car.json`.

| Fitted value (run at 14 cm/s) | |
|---|---|
| delay from command to visible effect | 0.25 s |
| motor response time | 0.45 s |
| tightest turn, right / left | about 9 / 11 cm radius |
| camera points left of the driving direction by | 4.9 degrees |

**Benchmark in simulation.** `benchmark.py` runs 9 one-minute races in which the car differs from the pilot's model. The
pilot is not told what changed. Score = average laps, counting 0 for a race that leaves the lane.

**Benchmark on the real car.** Laps in 60 s, average distance from the planned line, largest distance from the lane
centre. They are computed from the recorded video, so a run can be checked again later.

| Level | What | When |
|---|---|---|
| Unit | packet bytes, wheel direction, stop when the lane is lost, one simulated lap of the board | every change |
| Simulation | 9-race benchmark | every change to vision or control |
| Replay | the pilot is run on recordings of real races, failed ones included | after every session on the board |
| Car in the hand | `calibrate.py wheels` | before every session |
| Board, slow | 60 s at 14 cm/s | after every change |
| Board, race | 60 s at 24 cm/s | only after a clean slow run |
