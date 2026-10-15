# Autoscaling simulation (note 25)

Edges (standard): {1: 225, 2: 640, 4: 1200}; start 3 min; price $1.1/GPU-h (estimate); scale up at U > 70% of the edge, down after 10 min below {2: 100, 4: 300}; 1 step = 1 min. Not measured on a VLM or with LoRA.

| profile | policy | cost / day | minutes over the edge | worst U / edge | max replicas |
|---|---|---|---|---|---|
| weekday | autoscale 1/2/4 | $57 | 0 | 1.00 | 4 |
| weekday | static 4 x L4 | $106 | 0 | 1.00 | 4 |
| weekday | static 1 x L4 (24/7) | $26 | 563 | 5.33 | 1 |
| weekend | autoscale 1/2/4 | $26 | 0 | 0.22 | 1 |
| weekend | static 4 x L4 | $106 | 0 | 0.04 | 4 |
| weekend | static 1 x L4 (24/7) | $26 | 0 | 0.22 | 1 |
| spike | autoscale 1/2/4 | $29 | 4 | 3.38 | 4 |
| spike | static 4 x L4 | $106 | 0 | 1.00 | 4 |
| spike | static 1 x L4 (24/7) | $26 | 39 | 5.33 | 1 |
