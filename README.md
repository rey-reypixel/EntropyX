# EntropyX: Real-Time Behavioral Ransomware Detection for Windows

EntropyX watches how programs behave on Windows (files, processes, network)
and flags encryption and locker ransomware from that behavior, using two
models side by side: a supervised **XGBoost** classifier and an
**autoencoder** trained only on normal activity, to catch unknown (zero-day)
behavior.

The project also includes a thorough audit of the gap between "the model
tests well offline" and "the system works when it actually runs". The
numbers below are the honest ones from that audit.

## Results (honest numbers)

| What | Result | Source |
|---|---|---|
| XGBoost accuracy, grouped 10×10-fold CV | **85.5%** (95% interval 84.9–86.1%) | `results/cross_validation_repeated.json` |
| Earlier reported 98.1% | ❌ Superseded: 61% of rows have an identical twin, so shuffled CV memorised them | `results/data_quality.json` |
| Autoencoder held-out F1, 10 seeds | 0.637 ± 0.020 | `results/autoencoder_variance.json` |
| Monitor self-noise after fixes | Down 97.8% (anomaly score 280.47 → 6.23, no attack) | `results/negative_control.json` |
| Live attack vs no-attack anomaly score | 13.45 vs 6.23 (2.16×, correct direction) | `results/finding12_attack_verification.json` |

## Known limitations

- **The classifier misses the demo attack.** During the simulated attack it
  still says goodware (99.85%). Its top feature, `directory_enumerated`, can
  only reach ~9 in the small demo folder, against a training median of 14
  and p90 of 809 for encryptor ransomware.
- **The anomaly threshold isn't recalibrated** to the new, lower noise floor,
  so a CRITICAL alert can still fire on ordinary activity.
- **Encryptor recall is capped** by the 12-feature projection: some
  encryptor and goodware rows collapse to the same feature vector.
- **Registry monitoring is a placeholder.**
- **Ransomware rows are reused** for both threshold search and final F1 in
  the autoencoder study, because only one ransomware dataset exists.

## Architecture

```
EntropyX/
├── monitor/          # Real-time monitors (file, process, network, registry
│                     #   placeholder), event collector, alert system
├── src/              # Preprocessing, training, inference engine,
│                     #   event aggregation, prevention system, evaluation
├── scripts/          # Audit studies: grouped/repeated CV, data quality,
│                     #   negative control, autoencoder variance, final training
├── results/          # JSON outputs of every audit study
├── models/           # Trained models and scalers (+ dated backups)
├── datasets/         # Source dataset and self-collected normal activity
├── demo/             # Harmless ransomware-behavior simulator + runbook
├── tests/            # pytest suite
├── paper_draft/      # IEEE-style paper draft
├── config.json       # Thresholds and monitor settings
└── main.py           # Entry point
```

Full write-ups: `report.txt` (every change and why), `bugs_debugs.txt`
(all 13 findings), `please_study_this.txt` (study guide).

## Installation

### Prerequisites

- Python 3.8+
- Windows OS (for registry monitoring and process monitoring)

### Dependencies

```bash
pip install watchdog psutil pandas numpy scikit-learn xgboost tensorflow joblib
```

## Quick Start

### 1. Train ML Models (First Time Only)

```bash
# Preprocess data
python src/preprocessing.py

# Train practical XGBoost model
python src/train_practical_xgboost.py

# Train autoencoder for anomaly detection
python src/train_autoencoder.py
```

### 2. Start Monitoring

```bash
# Start with default settings (monitors test_folder)
python main.py

# Monitor a specific folder
python main.py --folder "C:\path\to\monitor"

# Disable ML classification (data collection only)
python main.py --no-ml

# Use custom configuration
python main.py --config custom.json
```

### 3. Monitor Logs

- **Events**: `monitor/logs/events.csv` - All collected system events
- **Alerts**: `monitor/logs/alerts.csv` - Detection alerts
- **Alerts JSON**: `monitor/logs/alerts.json` - Alerts in JSON format

## Configuration

Edit `config.json` to customize the system:

```json
{
  "monitoring": {
    "enabled_monitors": ["file", "process", "network"],
    "monitor_folder": "test_folder"
  },
  "ml": {
    "enabled": true,
    "classification_threshold": 0.7,
    "anomaly_threshold": 0.5
  },
  "alerts": {
    "enabled": true,
    "critical_threshold": 0.7,
    "warning_threshold": 0.5
  }
}
```

## Detection logic

- **XGBoost classifier:** three classes, G (goodware), E (encryptor
  ransomware), L (locker ransomware). CRITICAL alert above 70% confidence.
- **Autoencoder:** trained only on goodware; high reconstruction error means
  anomalous behavior.
- **Alert levels:** CRITICAL, WARNING, INFO, logged to
  `monitor/logs/alerts.csv` and `alerts.json`.

### The 12 behavioral features

`file_read`, `file_created`, `regkey_written`, `regkey_read`, `apistats`,
`command_line`, `directory_enumerated`, `dll_loaded`, `tree_command_line`,
`arguments`, `urls`, `proc_pid`. They are collected per 30-second window.
`dll_loaded` is clipped at 150 to remove the monitor's own library-loading
noise.

## Safe demo

`demo/simulate_ransomware_behavior.py` mimics ransomware behavior on a
throwaway folder without real encryption or harm. See `demo/DEMO_RUNBOOK.md`.

## Tests

```bash
pytest tests
```

## Dataset

Herrera-Silva, J.A.; Hernández-Álvarez, M. "Dynamic Feature Dataset for
Ransomware Detection Using Machine Learning Algorithms." *Sensors* 2023,
23(3), 1053. DOI: [10.3390/s23031053](https://doi.org/10.3390/s23031053)

## License

[Business Source License 1.1](LICENSE) — source-available, **not** open source.

Free for non-production use: personal projects, evaluation, research, and teaching.
**Any production or commercial use requires a paid commercial license.**
On **2030-08-19** this version converts automatically to Apache License 2.0.

Commercial and production licensing: **mahashreyaa@gmail.com**

## Disclaimer

This software is provided as-is for ransomware detection research. Always test in a controlled environment before production deployment.
