# Results

## Real car, pink board (100 x 70 cm), 27 December 2026

| Time | Speed set | Result | Laps in 60 s | What we learned |
|---|---|---|---|---|
| 16:24 | 25% throttle | moved about 30 cm | - | the throttle range was too weak |
| 16:32 | 15%, stronger throttle range | turned too wide in a bend and fell off | - | only half of the steering range was used |
| 20:51-20:53 (5 runs) | 18 cm/s | left the board after about 1.5 s | - | the car really did about 35 cm/s, and the camera points left of the driving direction |
| 21:27 (2 runs) | 14 cm/s | zigzag, left the lane at the corner | - | commands took effect 0.65 s late |
| 21:47 | 14 cm/s | **finished** | **2.57** | delay down to 0.28 s |
| 22:05 | 24 cm/s | **finished** | **4.58** | goal of 4 laps reached |
| 22:37 | about 25 cm/s | **finished** | **4.58** | the result repeats |
| 22:38 | about 30 cm/s | **finished** | **5.40** | our best clean run |
| 22:42 | about 35 cm/s | finished | 6.38 | fastest, but the outer wheels touched the border about three times |
| 22:46 | about 24 cm/s | **finished** | **4.41** | |

Between 22:33 and 22:46 eight more runs ended early, after about 3 to 35 s. They were not analysed. For the runs from 22:37
the speed is the average measured from the video.

**The best clean run in numbers** (22:38, computed from its video): average speed 29.5 cm/s; average distance from the planned
line 0.71 cm, largest 2.7 cm; largest distance from the lane centre 0.34 of the lane width. The car takes up 0.13 on each
side of its centre, so its whole body stayed inside the borders (0.47 < 0.50).

Every frame's wheel and speed: [race_30cms_commands.csv](../results/race_30cms_commands.csv).

![Path of the best clean run: planned line in green, driven path in blue](run_30cms.jpg)

**The main bug.** The video decoder used every processor core, and each extra decoding thread holds one frame back. In a
test on another computer the decoder added 0.68 s with 16 threads and 0.08 s with one. The car was steering by an old picture. With
one thread the measured delay fell from 0.66 s to 0.28 s, and the zigzag stopped.

## Simulation, 24 cm/s

| condition | result | laps | max offset | mean offset |
|---|---|---|---|---|
| nominal | finished | 4.42 | 0.30 | 0.10 |
| video delay 0.10 s | finished | 4.42 | 0.29 | 0.10 |
| video delay 0.45 s | finished | 4.43 | 0.29 | 0.10 |
| motor 20% weaker | finished | 4.24 | 0.28 | 0.09 |
| motor 25% stronger | finished | 4.63 | 0.29 | 0.10 |
| steering 12% weaker | finished | 4.36 | 0.35 | 0.11 |
| slow steering | finished | 4.39 | 0.29 | 0.10 |
| camera turned 2 deg more | finished | 4.47 | 0.28 | 0.08 |
| heavy noise, dim light | finished | 4.43 | 0.29 | 0.10 |

9 of 9 clean races, average 4.42 laps. At 28 cm/s also 9 of 9, average 5.15 laps.
Offsets are in lane widths, from the lane centre to the car's centre.

## Conclusion

Finding the lane was the easy part. The hard part was knowing how the real car behaves: how fast it goes for a given throttle, where its
camera points and, above all, how old the picture is. The simulator looked perfect while its assumptions were wrong. Progress came from
recording every failure and fitting the model to it.

**Limits.** Several runs ended early, and all runs were on one board and in one room. The map belongs to this board: a new board needs a new
photo. In the bend at the end of the long straight the camera sees little of the board, and the position is less certain there.
