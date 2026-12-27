# Software Requirements Specification

**Users:** a student who runs a race (no programming needed) and course staff who judge it.
**Equipment:** WiFi FPV mini car, laptop with Python, phone with a browser, printed or drawn track.

## Functional requirements

| ID | The system shall | Checked by |
|---|---|---|
| F1 | read live video from the car | `calibrate.py video` |
| F2 | find the lane centre in each frame and mark it in yellow | overlay video, checked by eye |
| F3 | compute wheel (0 to 100%, 50 = straight) and speed (0 to 100%), forward only | unit test |
| F4 | send the commands to the car at 20 packets per second | packet test |
| F5 | drive with no human input between Start and Stop | race recording |
| F6 | end the race after 60 seconds | simulated race |
| F7 | be started, watched and stopped from a phone browser | demo |
| F8 | save the original video, overlay video and CSV of every race | files in `runs/` |
| F9 | run the same control code in the simulator and on the car | both use `race/loop.py` |
| F10 | locate itself on a board with black lines from the camera alone | match score in every recording |
| F11 | measure the video delay while driving and correct for it | replay of real recordings |

## Quality requirements

| ID | Requirement |
|---|---|
| Q1 | At least one full lap in 60 s without leaving the lane (pass condition). Our own goal: 4 laps |
| Q2 | Compute time under 40 ms per frame on a normal laptop, no GPU |
| Q3 | The car stops within 1 s if the lane is lost, the video stops or the program freezes |
| Q4 | A new user can start a race from the README in 10 minutes |
| Q5 | At least 8 of 9 benchmark races are clean at the default speed |

## Definitions
**Leaving the lane:** part of the car's body crosses a border line. **Lap:** return to the start point after the
full track. **W:** one lane width, border to border; the unit of length in the code.
