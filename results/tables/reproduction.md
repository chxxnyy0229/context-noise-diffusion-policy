Re-evaluation of the released checkpoints (authors' eval.py, 50 test seeds from 4300000):
| run | train_0 | train_1 | train_2 | mean ± SE |
|---|---|---|---|---|
| score | 0.918 | 0.918 | 0.893 | 0.910 ± 0.008 |

Recomputed from the public training logs (evaluated every 50 epochs):
| run | #evals | max | mean of last 10 | mean of 10 lowest train loss |
|---|---|---|---|---|
| train_0 | 100 | 0.973 | 0.922 | 0.920 |
| train_1 | 100 | 0.952 | 0.900 | 0.900 |
| train_2 | 100 | 0.911 | 0.891 | 0.891 |
| mean |  | 0.946 | 0.904 | 0.904 |
| paper (Table 1) |  | 0.95 | 0.91 |  |
