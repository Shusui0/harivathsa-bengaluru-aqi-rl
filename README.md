# Bengaluru Tomorrow Air Quality Prediction & Clean-Route RL

**Author:** Harivathsa M S  
**Folder:** `ml-projects/Harivathsa_M_S/` (fully self-contained)

## Overview
1. **Supervised ML:** Predict tomorrow's (`t + 1`) Bengaluru `AQI_Bucket` using only today's (`t`) and earlier air pollutant measurements, compared against a `"tomorrow = today"` persistence baseline.
2. **Unsupervised ML:** Group Bengaluru training days into pollution patterns using K-Means clustering.
3. **Reinforcement Learning (Simulation):** Compare Q-learning and SARSA over 5 random seeds in a simulated 8x8 city pollution grid where the agent learns the cleanest route from A to B.

## Folder Structure
- `data/city_day.csv`: India Air Quality dataset (filtered to Bengaluru).
- `src/run.py`: Single entry point for ML training, evaluation, K-Means, plots, and RL.
- `src/rl_city.py`: Simulated 8x8 city grid environment and Q-learning / SARSA trainer.
- `models/`: Saved `preprocess.joblib` and trained classifiers (`LogisticRegression`, `DecisionTree`, `RandomForest`, `LightGBM`).
- `results/`: Metrics CSVs, plots, checkpoints, and `run_log.jsonl`.
- `report.md`: Simple-word project report.
- `viva_notes.md`: 15 viva questions and answers.

## How to Run
```bash
python src/run.py
```
To ignore checkpoints and retrain from scratch:
```bash
python src/run.py --no-resume
```
