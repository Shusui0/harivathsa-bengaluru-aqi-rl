# Viva Questions & Answers: Bengaluru Tomorrow AQI & Clean-Route RL

## Q1. What problem does your project solve?
It predicts tomorrow's air quality category in Bengaluru using only today's and past pollutant readings, and compares two RL algorithms on a simulated city grid to find the cleanest path from A to B.

In detail, we filter the Kaggle India Air Quality dataset down to Bengaluru's 2,009 daily records (`2015-01-01` to `2020-07-01`), engineer past-only features (`t`, `t-1`, 3-day and 7-day rolling averages), and predict tomorrow's (`t+1`) `AQI_Bucket`. We also cluster training days with K-Means and run Q-learning vs SARSA over 5 seeds.

For example, given today's `PM2.5`, `NO2`, `AQI`, and past 7-day average, the model predicts whether tomorrow will be `Good`, `Satisfactory`, or `Moderate`.

---

## Q2. Why did you only use today's and earlier values as inputs?
Using tomorrow's or future values would leak the answer into the input, which is impossible in real life.

In detail, at day `t`, every feature is built using `.shift(0)`, `.shift(1)`, `.rolling(3)`, or `.rolling(7)` on chronologically sorted dates, while the target is `.shift(-1)`. No future row ever enters a feature calculation.

For example, when predicting Tuesday's air quality on Monday evening, we only have Monday's and Sunday's readings, never Wednesday's.

---

## Q3. How did you split the dataset, and why not use random K-Fold?
We used a strict chronological split (`70%` earliest train, `15%` middle validation, `15%` latest future test) instead of random splitting.

In detail, weather and pollution persist over consecutive days. Random splitting puts Tuesday in training and Wednesday in testing, letting the model memorize nearby days and artificially inflate scores. Our split enforces `train_max_date (2018-12-07) < val_min_date (2018-12-08)` and `val_max_date (2019-09-18) < test_min_date (2019-09-19)`.

For example, the model learns from 2015–2018, tunes hyperparameters on 2018–2019, and is tested once on late 2019–2020.

---

## Q4. How did you handle missing values without causing data leakage?
We dropped `Xylene` (100% missing), used causal forward-fill up to 3 past days (`ffill(limit=3)`), fit median imputation strictly on the training set, and dropped rows with missing labels.

In detail, forward-fill only carries past sensor measurements forward into short gaps (never backward-fill from future days). Remaining early gaps receive medians computed from the 1,330 training rows only (`SimpleImputer`). Rows missing `AQI_Bucket` (99 raw rows; 108 total after `t -> t+1` alignment) are dropped rather than fabricated.

For example, if `PM10` is blank on day `t`, it uses day `t-1`'s value or the 2015–2018 training median, never day `t+1`.

---

## Q5. What is the `"tomorrow = today"` baseline, and why include it?
It is a zero-learning benchmark that predicts tomorrow's air quality category will simply equal today's category.

In detail, air quality is strongly autocorrelated, meaning consecutive days often share the same bucket. Comparing against persistence proves whether complex ML models actually learn useful transition signals beyond simple inertia.

For example, if today is `Satisfactory`, the baseline always predicts tomorrow is `Satisfactory`.

---

## Q6. Why did the `"tomorrow = today"` baseline score higher accuracy (`0.8566`) than LightGBM (`0.8357`) on the test set?
Because the future test period (`2019-09-19` to `2020-06-30`) included the 2020 COVID-19 lockdown, when Bengaluru stayed `Satisfactory` for 235 out of 286 days.

In detail, on the 2018–2019 validation set LightGBM (`0.5602` macro F1) beat the baseline (`0.4628`) clearly. During 2020, air quality changed much less often, favoring persistence overall—yet LightGBM (`0.70` vs `0.60` on `Good`, `0.6341` vs `0.5854` on `Moderate`) and Random Forest (`0.80` on `Good`, `0.7561` on `Moderate`) had much better recall on non-`Satisfactory` days.

For example, persistence misses transitions into `Good` or `Moderate` days more often because it can only predict a change one day too late.

---

## Q7. Why are `Recall_Poor` and `Recall_Very Poor` `NaN` in the test table?
No `Poor` or `Very Poor` days occurred in Bengaluru during the future test period (`2019-09-19` to `2020-06-30`), so recall (`TP / (TP + FN)`) has zero denominator (`n = 0`).

In detail, the raw dataset had 36 `Poor` days and 5 `Very Poor` days, all occurring in 2015–2019 before the test window. We report both `Test_Macro_F1_Present` (over the 3 classes that appeared in test: `0.6611` for LightGBM) and `Test_Macro_F1_All5` (`0.3967`) transparently.

For example, you cannot measure how many `Poor` days a model caught if zero `Poor` days happened in that test period.

---

## Q8. Why use Macro F1 and per-class recall instead of accuracy alone?
Accuracy is dominated by the majority class (`Satisfactory` is 82% of test days), whereas macro F1 and per-class recall weigh rare classes equally.

In detail, a model that predicts `Satisfactory` every single day would still get ~82% accuracy on test while failing 100% of `Good` and `Moderate` days. Macro F1 averages F1 equally across classes, exposing minority-class failures.

For example, Decision Tree scored `0.7797` accuracy yet got `0.0` recall on `Good` days (`n=10`), dropping its macro F1 to `0.4778`.

---

## Q9. How did you prevent overfitting and wasted compute during tuning?
We used Optuna with a 15-trial no-improvement early stopper, LightGBM validation early stopping (`30` rounds), and a 100-minute hard timer.

In detail, if 15 consecutive Optuna trials fail to beat the best validation macro F1, the study stops automatically. Tree models also limit depth/leaf size, and checkpoints allow resuming without re-running completed models.

For example, LightGBM stopped after 31 trials in `29.3` seconds instead of wasting hours on redundant trials.

---

## Q10. What did K-Means reveal about Bengaluru's pollution patterns?
Fitting K-Means (`k=2..6`) on training pollutant data found `k=3` best (silhouette `0.2268`), separating days into mild, dusty/traffic, and high-CO regimes.

In detail, Cluster 1 (871 days) had low particulate matter (`PM2.5 = 27.25`, `AQI = 79.25`), Cluster 0 (388 days) had elevated dust and nitrogen dioxide (`PM2.5 = 57.39`, `PM10 = 120.71`, `AQI = 123.05`), and Cluster 2 (71 days) captured severe `CO` spikes (`CO = 15.24`, `AQI = 162.03`).

For example, city planners can tell apart normal days from dust-heavy days and rare carbon-monoxide spike episodes.

---

## Q11. Why did you fit K-Means and StandardScaler only on the training set?
Fitting scalers or clusters on the full dataset leaks future means, standard deviations, and cluster boundaries into training.

In detail, `StandardScaler.fit_transform` and `KMeans.fit` only ever saw the 1,330 training rows (`2015-03-21` to `2018-12-07`), and `.transform` applied those fixed training statistics to validation and test.

For example, unusually clean 2020 lockdown values cannot pull down the training mean used to standardize 2016 inputs.

---

## Q12. What is the RL city grid solving, and is it real Bengaluru data?
It is a **simulated 8x8 grid world** where an agent learns the path from A `(0, 0)` to B `(7, 7)` with minimum total pollution penalty.

In detail, each cell carries a fixed simulated pollution cost (`1` for clean corridors up to `20` for central hotspots), and reaching B adds `+60`. It is strictly a simulation to compare tabular RL algorithms, not live GPS or street-level traffic routing.

For example, the agent learns to detour around the high-cost `14–20` center zone even though a straight diagonal would look shorter on distance alone.

---

## Q13. What is the difference between Q-learning and SARSA in your RL experiment?
Q-learning is off-policy (updates toward the best possible next action), while SARSA is on-policy (updates toward the action actually taken by its exploration policy).

In detail, Q-learning uses `r + gamma * max_a' Q(s', a')` and SARSA uses `r + gamma * Q(s', a')` where `a'` comes from epsilon-greedy exploration. Across 5 seeds over 700 episodes, both achieved 100% arrival rate (`5/5` greedy success) and found 14-step routes with `17.0` (Q-learning) and `17.6` (SARSA) average pollution exposure; Q-learning reached `42.098` mean reward (last 100 episodes) vs SARSA's `41.088`.

For example, SARSA accounts for exploratory side-steps during training, making its average training return slightly lower while still converging to the clean corridor.

---

## Q14. Why run RL across 5 random seeds instead of 1?
Epsilon-greedy exploration and tie-breaking are random, so one lucky or unlucky run can mislead you.

In detail, averaging and plotting standard deviation across 5 fixed seeds (`42, 101, 202, 303, 404`) proves the learning curve and convergence are repeatable (`std = 0.120` for Q-learning, `0.741` for SARSA).

For example, showing a shaded +/- 1 std band across 5 seeds proves both algorithms reliably find the clean route every time.

---

## Q15. Which features mattered most in LightGBM, and how would you improve this project further?
Today's `AQI`, `today_bucket_id`, recent `PM2.5`/`PM10`/`CO` values, and 3-day/7-day rolling averages mattered most, and adding weather forecasts would help next.

In detail, air quality tomorrow depends heavily on today's baseline pollution plus whether rain, wind speed, or temperature inversions clear or trap particles. Because `city_day.csv` lacks weather columns (wind, rain, humidity), ML cannot foresee sudden rain washouts.

For example, adding past-day wind speed and forecasted rainfall would help predict sudden jumps from `Moderate` to `Good`.
