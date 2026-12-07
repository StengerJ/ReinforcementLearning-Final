# Pilot runs (Task 7): one change per pilot

| # | Change | Variant | Decisions | Result | Diagnosis |
|---|---|---|---|---|---|
| 1 | initial reward: cos a - 0.1 th^2 - 0.001 thd^2 - 0.05 u^2 + 1.0 [|a|<10 deg], penalty 10; best actor by return | no delay | 50k (stopped) | eval success 0.6 at 30k, 0.2 at 40k-50k while return kept rising (2.6) | spinning local optimum: reaches upright at 0.23 s, then the pendulum keeps rotating through the top (only 18% of the last 5 s within 20 deg); pendulum damping is 0, so spinning is nearly free and farms cos a + bonus |
| 2 | add pendulum-speed cost w_alpha_dot = 0.005 (ad^2); pick best actor by eval success, then return | both | 100k | no-delay run: hangs, success 0 throughout (return about -10). Delay run: escapes at 60k-100k, final eval success 1.0 at 0 ms, 0.6 at 40 ms, return 15.7 | the reward is fine; escaping the hanging start is exploration luck per seed, so 100k is too short. Kept as DEFAULT_REWARD; report runs use 300k decisions and 3 seeds per variant |
| 3 | w_alpha_dot = 0, w_spin = 0.02 (speed cost only near the top) | no delay | 100k | success 0 throughout, return about -7.6 | no better than pilot 2 at escaping the bottom; dropped |
