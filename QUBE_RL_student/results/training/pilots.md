# Pilot runs (Task 7): one change per pilot

| # | Change | Variant | Decisions | Result | Diagnosis |
|---|---|---|---|---|---|
| 1 | initial reward: cos a - 0.1 th^2 - 0.001 thd^2 - 0.05 u^2 + 1.0 [|a|<10 deg], penalty 10; best actor by return | no delay | 50k (stopped) | eval success 0.6 at 30k, 0.2 at 40k-50k while return kept rising (2.6) | spinning local optimum: reaches upright at 0.23 s, then the pendulum keeps rotating through the top (only 18% of the last 5 s within 20 deg); pendulum damping is 0, so spinning is nearly free and farms cos a + bonus |
| 2 | add pendulum-speed cost w_alpha_dot = 0.005 (ad^2); pick best actor by eval success, then return | both | 100k | (running) | |
