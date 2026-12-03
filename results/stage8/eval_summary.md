# Stage 8 final evaluation (10 seeds per setup: 100, 101, 102, 103, 104, 105, 106, 107, 108, 109)

Mean ± std over seeds. Lower is better for everything except coverage.

| Setup | Coverage % | Steps to 95 % (reached) | Obstacle hits | Drone-drone breaches | Safety overrides | Total 'collisions' | Path (m) | Battery |
|---|---|---|---|---|---|---|---|---|
| S7-oracle a=0 | 99.52 ± 0.02 | 871 ± 97 (10/10) | 10.7 ± 18.6 | 53.8 ± 52.8 | 442.2 ± 130.1 | 64.5 ± 49.8 | 10532 ± 1267 | 1490 ± 209 |
| S7-oracle a=0.35 | 89.36 ± 2.59 | n/a (0/10) | 13.8 ± 32.2 | 67.5 ± 46.1 | 311.6 ± 71.3 | 81.3 ± 56.9 | 10030 ± 345 | 1831 ± 82 |
| S7-lidar a=0 | 98.89 ± 0.59 | 1172 ± 174 (10/10) | 4.3 ± 12.2 | 48.8 ± 21.3 | 1340.8 ± 265.6 | 53.1 ± 27.7 | 10524 ± 809 | 1781 ± 137 |
| S7-lidar a=0.1 | 98.69 ± 0.63 | 1200 ± 279 (10/10) | 1.7 ± 4.2 | 45.3 ± 25.4 | 1252.2 ± 343.1 | 47.0 ± 24.3 | 10809 ± 665 | 1805 ± 85 |
| S7-lidar a=0.2 | 97.67 ± 1.52 | 1402 ± 316 (10/10) | 0.3 ± 0.6 | 33.7 ± 23.0 | 1151.0 ± 227.7 | 34.0 ± 22.8 | 10564 ± 1028 | 1797 ± 130 |
| S7-lidar a=0.35 | 87.92 ± 5.76 | n/a (0/10) | 0.0 ± 0.0 | 41.5 ± 20.4 | 773.4 ± 211.5 | 41.5 ± 20.4 | 9180 ± 527 | 1838 ± 98 |
| S8-sensor a=0 | 98.77 ± 0.73 | 1269 ± 197 (10/10) | 0.2 ± 0.6 | 61.3 ± 45.4 | 1347.8 ± 291.9 | 61.5 ± 45.4 | 10728 ± 684 | 1838 ± 110 |
| S8-sensor a=0.1 | 96.16 ± 3.73 | 1294 ± 211 (7/10) | 1.5 ± 4.5 | 42.2 ± 31.3 | 1544.8 ± 413.6 | 43.7 ± 29.6 | 9976 ± 1424 | 1778 ± 93 |
| S8-sensor a=0.2 | 97.44 ± 2.37 | 1370 ± 227 (9/10) | 3.0 ± 9.0 | 52.5 ± 41.1 | 1219.4 ± 263.6 | 55.5 ± 40.6 | 10566 ± 663 | 1821 ± 89 |
| S8-sensor a=0.35 | 86.14 ± 5.32 | n/a (0/10) | 0.0 ± 0.0 | 41.9 ± 25.3 | 699.8 ± 219.8 | 41.9 ± 25.3 | 9204 ± 605 | 1848 ± 75 |
| S8-last a=0 | 98.66 ± 0.75 | 1189 ± 175 (10/10) | 6.2 ± 18.6 | 52.9 ± 43.6 | 1389.5 ± 210.4 | 59.1 ± 46.6 | 10225 ± 859 | 1774 ± 88 |
| S8-last a=0.1 | 98.61 ± 0.90 | 1208 ± 286 (10/10) | 1.8 ± 4.1 | 75.3 ± 63.2 | 1260.1 ± 325.3 | 77.1 ± 62.3 | 10732 ± 1173 | 1819 ± 110 |
| S8-scratch a=0 | 88.46 ± 8.34 | 1845 ± 58 (4/10) | 0.1 ± 0.3 | 115.2 ± 83.3 | 1066.9 ± 211.3 | 115.3 ± 83.2 | 7427 ± 844 | 1796 ± 108 |

- S7 = Stage 7 policy (2.38M steps, 84 inputs). S8 = Stage 8 policy (156 inputs incl. LiDAR, ultrasonic, accelerometer), warm-started from S7 and fine-tuned. S8-sensor = best model by the training-time evaluation; S8-last = model when training stopped. S8-scratch = Stage 8 trained from zero (first attempt).
- oracle = avoidance override uses perfect obstacle knowledge (how Stage 7 was trained and reported).
- lidar = override triggered by the simulated LiDAR (< 1.17 m), the only option on a real drone / in ROS 2.
- a = FA/RA blend weight (0 = pure PPO, 0.35 = PPO + Firefly + Raven).
- 'Total collisions' = obstacle hits + drone-drone separation breaches (< 1.8 m), the Stage 7 definition.
