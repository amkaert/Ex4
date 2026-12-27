# Short review of related simulators

| Simulator | What it is | For this project |
|---|---|---|
| [Donkey Car simulator](https://docs.donkeycar.com/guide/deep_learning/simulator/) | Unity simulator with a Python "gym" interface for small RC cars | Closest in spirit, with a configurable camera. Our own track would have to be built in Unity |
| [Gym-Duckietown](https://github.com/duckietown/gym-duckietown) | Lane-following simulator in Python and OpenGL | Light and proven for lane following, but tied to Duckietown roads and robots |
| [CARLA](https://carla.org) | High-fidelity simulator of full-size cars in cities | Far heavier than needed; wrong scale of car, camera and road |
| **Ours** (`race/sim.py`) | A photo of the real track, seen through the car's camera geometry | Chosen |

**Why our own.** The task asks for a simulation as close as possible to the real video. The hard parts here are the
exact track, the low camera and the late video, and a small simulator can copy those directly:

- the floor is a flattened photo of the actual board, including the drawn road sign that confused an early version;
- the camera model (height, tilt, lens distortion) was fitted to our own recordings on the board;
- video delay, slow motor and steering, blur, noise and a crooked steering wheel can all be switched on.

**Limits.** No wheel slip, flat board, simple room background. A simulator is only as good as its car model: ours first
assumed a wrong video delay, so races that were perfect in simulation failed on the board. After fitting the
model to real recordings it predicted 4.4 laps at 24 cm/s, and the car drove 4.58.
