# SVHN Experiment Runner and Reporting HOWTO

## 1. Purpose

This document describes how to:

* configure SVHN experiments using YAML;
* run one or more experiments;
* persist experiment data in the SQLite database;
* manage application sessions;
* export experiment results;
* export all experiments belonging to an existing session;
* generate individual and comparison reports;
* re-export results without retraining.

The application has two distinct workflows:

```text
RUN
    YAML configuration
        ↓
    Dataset
        ↓
    Experiment execution
        ↓
    Database
        ↓
    Export


EXPORT
    Existing database
        ↓
    Session selection
        ↓
    Experiment selection
        ↓
    Export
```

The second workflow does **not** require the dataset and does **not** run any training.

---

# 2. Requirements

The application expects the project to be installed and executable as a Python module.

Run commands from the project root:

```bash
python -m svhn.main ...
```

The application uses:

* Python
* NumPy
* PyYAML
* h5py
* TensorFlow/Keras
* Bokeh
* Matplotlib

The database is SQLite and is created automatically when running experiments.

---

# 3. Running Experiments

The `run` command executes every experiment defined in a YAML configuration:

```bash
python -m svhn.main run config.yaml
```

For example:

```bash
python -m svhn.main run configs/svhn.yaml
```

The YAML file controls:

* dataset location;
* output directory;
* experiment definitions;
* model architecture;
* optimizer;
* learning rate;
* batch size;
* number of epochs;
* scoring configuration;
* whether the test set is evaluated.

---

# 4. YAML Configuration

A minimal configuration looks like this:

```yaml
data:
  path: data/svhn.h5

output:
  path: output

experiments:
  - name: ANN (params)
    architecture: ann
    optimizer: adam
    learning_rate: 0.001
    batch_size: 128
    epochs: 20
    evaluate_test_set: true
    scoring_average: weighted
```

The configuration contains three top-level sections:

```yaml
data:
  ...

output:
  ...

experiments:
  ...
```

All three are important for a normal training run.

---

# 5. Data Configuration

The `data` section specifies the SVHN HDF5 file:

```yaml
data:
  path: data/svhn.h5
```

The HDF5 file must contain:

```text
X_train
y_train
X_val
y_val
```

and may optionally contain:

```text
X_test
y_test
```

If one of `X_test` or `y_test` exists, the other must also exist.

The expected image shape is:

```text
(N, 32, 32)
```

The expected label shape is:

```text
(N,)
```

The test set is never used for training or validation.

---

# 6. Output Configuration

The `output` section specifies where the database and generated reports are stored:

```yaml
output:
  path: output
```

The application creates:

```text
output/
    experiments.db
    ...
```

The SQLite database is therefore located at:

```text
output/experiments.db
```

Exported files are also written below the configured output directory.

---

# 7. Experiment Definitions

Each item in `experiments` describes one experiment:

```yaml
experiments:
  - name: ANN (params)
    architecture: ann
    optimizer: adam
    learning_rate: 0.001
    batch_size: 128
    epochs: 20
```

The following fields are required:

```text
name
architecture
optimizer
learning_rate
batch_size
epochs
```

Additional configuration can be supplied for the selected architecture.

---

# 8. Experiment Names

Every experiment **must have a meaningful name**.

The database experiment ID is an internal identifier and should not be used as the human-readable experiment name.

Good:

```yaml
name: ANN (params)
```

```yaml
name: CNN (3x3 filters)
```

```yaml
name: CNN + GRU (128 units)
```

Less useful:

```yaml
name: Experiment 1
```

The name is used by reporting and export functionality.

For example, generated files may look like:

```text
ann_params_run_1_epochs.csv
ann_params_run_1.json
ann_params_run_1_loss.png
ann_params_run_1_accuracy.png
ann_params_run_1.tex
```

The database ID remains the stable identifier used internally.

---

# 9. Scoring Configuration

Classification scoring is configured per experiment.

For example:

```yaml
scoring_average: weighted
```

Supported values are:

```text
macro
micro
weighted
```

If omitted, the default is:

```yaml
scoring_average: weighted
```

The selected strategy is persisted with the experiment configuration.

The resulting scores include:

* test accuracy;
* precision;
* recall;
* F1 score.

These values are persisted in the database and subsequently used by the reporting system.

---

# 10. Test Set Evaluation

An experiment can explicitly request evaluation on the held-out test set:

```yaml
evaluate_test_set: true
```

If this is enabled, the HDF5 file must contain:

```text
X_test
y_test
```

For example:

```yaml
- name: CNN (baseline)
  architecture: cnn
  optimizer: adam
  learning_rate: 0.001
  batch_size: 128
  epochs: 20
  evaluate_test_set: true
  scoring_average: weighted
```

If the test datasets are missing, the application stops before executing the experiment.

---

# 11. Example Multi-Experiment Configuration

A realistic configuration can contain multiple experiments:

```yaml
data:
  path: data/svhn.h5

output:
  path: output

experiments:

  - name: ANN (params)
    architecture: ann
    optimizer: adam
    learning_rate: 0.001
    batch_size: 128
    epochs: 20
    evaluate_test_set: true
    scoring_average: weighted

  - name: CNN (baseline)
    architecture: cnn
    optimizer: adam
    learning_rate: 0.001
    batch_size: 128
    epochs: 20
    evaluate_test_set: true
    scoring_average: weighted

  - name: CNN (larger)
    architecture: cnn
    optimizer: adam
    learning_rate: 0.0005
    batch_size: 128
    epochs: 30
    evaluate_test_set: true
    scoring_average: weighted

  - name: CNN + GRU (128 units)
    architecture: cnn_gru
    optimizer: adam
    learning_rate: 0.0005
    batch_size: 128
    epochs: 30
    evaluate_test_set: true
    scoring_average: weighted
```

All four experiments are executed as part of one application session.

---

# 12. Application Sessions

Every execution of the `run` command creates an application session.

Conceptually:

```text
Session
    |
    +-- ExperimentPlan
    |      |
    |      +-- Experiment
    |
    +-- ExperimentPlan
    |      |
    |      +-- Experiment
    |
    +-- ExperimentPlan
           |
           +-- Experiment
```

The session identifies one complete application run.

The database therefore provides a natural way to group experiments.

---

# 13. Database Ownership

The database is created by the application:

```python
database = create_database(
    output_path,
)
```

The same database instance is then passed to the components that need persistence:

```python
session_manager = SessionManager(
    database=database,
)

plan_manager = ExperimentPlanManager(
    database=database,
    session_id=session_id,
)

executor = ExperimentExecutor(
    database=database,
)

exporter = ExperimentExporter(
    database=database,
    output_path=output_path,
)
```

The database is therefore deliberately **not a global singleton**.

`main.py` owns the database lifecycle.

This provides a clear dependency flow:

```text
main.py
   |
   +-- Database
         |
         +-- SessionManager
         +-- ExperimentPlanManager
         +-- ExperimentExecutor
         +-- ExperimentExporter
```

The same database contains the information needed for both execution and reporting.

---

# 14. Session Lifecycle

A normal run follows this lifecycle:

```text
create database
       ↓
start session
       ↓
create experiment plans
       ↓
execute experiments
       ↓
persist results
       ↓
export results
       ↓
end session
       ↓
dispose database
```

The session manager is responsible for session state.

On success:

```python
session_manager.end()
```

On failure:

```python
session_manager.fail()
```

Database cleanup is performed in the application's `finally` block:

```python
database.dispose()
```

---

# 15. Export During a Training Run

After the experiments have executed, their database IDs are collected:

```python
experiment_ids: list[int] = []

for ...:
    result = executor.execute(...)

    experiment_ids.append(
        result.experiment_id,
    )
```

The exporter is then given those IDs:

```python
exporter.export_all(
    experiment_ids=experiment_ids,
)
```

This is preferable to asking the exporter to discover unrelated experiments in the database.

The export therefore corresponds exactly to the experiments executed by the current run.

---

# 16. Export Formats

Each selected experiment can produce:

```text
CSV
JSON
PNG
Bokeh HTML
LaTeX
```

### CSV

Contains epoch-level training history together with aggregate classification scores.

Example:

```text
experiment
run
architecture
optimizer
epoch
train_loss
validation_loss
train_accuracy
validation_accuracy
test_accuracy
precision
recall
f1_score
duration_seconds
```

### JSON

Contains structured experiment information, including:

* session information;
* experiment plan;
* experiment metadata;
* aggregate scores;
* epoch history.

JSON is useful for machine-readable reporting and downstream processing.

### PNG

Static figures are generated for:

* training loss;
* validation loss;
* training accuracy;
* validation accuracy.

Static score comparison is also available.

### Bokeh HTML

Interactive HTML figures are generated for:

* training loss;
* training accuracy;
* test classification score comparison.

### LaTeX

LaTeX tables are generated for:

* individual experiment results;
* comparison of classification scores.

---

# 17. Comparison Reports

Comparison reports operate on a selected list of experiment IDs.

The comparison includes:

```text
Test accuracy
Precision
Recall
F1 score
```

For example:

```text
Model                    Run    Accuracy    Precision    Recall      F1
---------------------------------------------------------------------------
ANN (params)               1      0.5643       0.6101    0.5643    0.5680
CNN (baseline)             1      0.8942       0.8947    0.8942    0.8941
CNN (larger)               1      0.9152       0.9163    0.9152    0.9153
CNN + GRU (128 units)      1      0.9159       0.9168    0.9159    0.9159
```

The comparison can be exported as:

```text
experiment_comparison.png
experiment_comparison.html
experiment_comparison.tex
```

Only the experiments supplied to the exporter are included.

---

# 18. Exporting an Existing Session

A major advantage of persisting experiment information in the database is that experiments do not need to be trained again just to generate reports.

For example, suppose the database already contains:

```text
Session 1
    Experiment 1
    Experiment 2
    Experiment 3
    Experiment 4
```

The reporting workflow can simply retrieve Session 1 and export its experiments.

No:

* YAML experiment plan;
* SVHN dataset;
* TensorFlow model;
* training;
* validation;
* test-set evaluation

is required.

The database is the source of truth for the completed experiment results.

---

# 19. Export Command

The application should provide a separate `export` command for existing results.

The intended command structure is:

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 1 \
    --output exports/session-1
```

The three important parameters are:

```text
--database
    Location of the existing SQLite database.

--session-id
    ID of the session to export.

--output
    Directory into which exported files are written.
```

The output directory is independent of the database location.

This makes it possible to generate a new set of reports without modifying the original experiment directory.

---

# 20. Listing Available Sessions

Before exporting, the application should allow the user to discover the available sessions.

Conceptually:

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --output exports
```

The application can list the available sessions:

```text
Available sessions:

ID    Name    Status       Started
-----------------------------------------------
1     svhn    completed    2026-08-31 14:20
2     svhn    completed    2026-09-01 10:05
3     svhn    completed    2026-09-02 09:14
```

The user can then specify:

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 3 \
    --output exports/session-3
```

The exporter retrieves all experiments belonging to Session 3.

---

# 21. Session-to-Experiment Resolution

The export workflow resolves a session into experiment IDs.

Conceptually:

```python
experiments = database.get_session_experiments(
    session_id,
)

experiment_ids = [
    experiment.id
    for experiment in experiments
]
```

The resulting IDs are passed to:

```python
exporter.export_all(
    experiment_ids=experiment_ids,
)
```

The exporter therefore remains independent of the interactive session-selection process.

Its responsibility is simply:

```text
experiment IDs
      ↓
retrieve persisted data
      ↓
generate reports
```

---

# 22. Why Export Uses Experiment IDs

The exporter supports several selection mechanisms:

```python
exporter.export_all(
    experiment_id=1,
)
```

for one experiment,

```python
exporter.export_all(
    experiment_ids=[1, 2, 3, 4],
)
```

for an explicit collection,

and:

```python
exporter.export_all(
    session_id=3,
)
```

for all experiments in a session.

The application-level session export can therefore resolve the session first and pass the resulting experiment IDs to the exporter.

This gives the exporter flexibility without coupling it to the command-line interface.

---

# 23. Re-Exporting Results

An existing experiment can be exported multiple times.

For example:

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 3 \
    --output reports/paper
```

Later:

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 3 \
    --output reports/final
```

The experiments do not need to be retrained.

This is particularly useful when:

* the report layout changes;
* new export formats are added;
* figures need to be regenerated;
* LaTeX output needs to be regenerated;
* a paper or dissertation needs updated tables;
* the original training environment is no longer available.

---

# 24. Recommended Directory Structure

A project can use a structure such as:

```text
SVHN-project/
│
├── configs/
│   └── svhn.yaml
│
├── data/
│   └── svhn.h5
│
├── output/
│   ├── experiments.db
│   └── ...
│
├── reports/
│   ├── session-1/
│   ├── session-2/
│   └── final/
│
└── src/
    └── svhn/
        ├── main.py
        ├── database.py
        ├── session.py
        ├── experimentplan.py
        ├── export.py
        └── preprocessing.py
```

The important separation is:

```text
data/
    input data

output/
    database and normal run output

reports/
    independently generated reports
```

---

# 25. Typical Workflow

## First run

Create the configuration:

```text
configs/svhn.yaml
```

Run:

```bash
python -m svhn.main run configs/svhn.yaml
```

The application:

```text
loads YAML
    ↓
loads SVHN
    ↓
creates database
    ↓
starts session
    ↓
creates plans
    ↓
trains experiments
    ↓
stores results
    ↓
exports reports
    ↓
ends session
```

---

# 26. Later Reporting Workflow

If the experiments have already been run:

```text
do NOT run training again
```

Instead:

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 1 \
    --output reports/session-1
```

The application:

```text
opens database
    ↓
finds session
    ↓
finds experiments
    ↓
loads persisted results
    ↓
generates reports
```

---

# 27. Example Complete Workflow

## Step 1 — Train

```bash
python -m svhn.main run configs/svhn.yaml
```

Suppose this creates:

```text
Session ID: 4
```

and the session contains:

```text
Experiment 7
Experiment 8
Experiment 9
Experiment 10
```

## Step 2 — Inspect the database

The database is:

```text
output/experiments.db
```

## Step 3 — Export later

```bash
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 4 \
    --output reports/session-4
```

## Step 4 — Generated reports

The output directory contains the individual experiment reports plus comparison reports:

```text
reports/session-4/
    ann_params_run_1_epochs.csv
    ann_params_run_1.json
    ann_params_run_1_loss.png
    ann_params_run_1_accuracy.png
    ann_params_run_1_loss.html
    ann_params_run_1_accuracy.html
    ann_params_run_1.tex

    ...

    experiment_comparison.png
    experiment_comparison.html
    experiment_comparison.tex
```

---

# 28. Important Design Principle

The database is the authoritative source for completed experiment results.

Training creates the data:

```text
YAML
  ↓
ExperimentPlan
  ↓
Experiment
  ↓
EpochResult
  ↓
ExperimentResult
```

Reporting consumes the data:

```text
Database
  ↓
Experiment
  ↓
EpochResult
ExperimentResult
  ↓
CSV / JSON / PNG / Bokeh / LaTeX
```

The reporting system should therefore never require retraining simply to reproduce a report.

---

# 29. Responsibilities of the Main Components

## `main.py`

Application orchestration and command-line handling.

Responsibilities:

* parse command-line arguments;
* load YAML;
* create the database;
* start/end sessions;
* create plans;
* execute experiments;
* invoke exporters;
* resolve sessions for existing-result exports.

It should not contain the implementation of database persistence or report generation.

## `database.py`

Persistence layer.

Responsibilities include:

* database connection;
* table creation;
* sessions;
* experiment plans;
* experiments;
* epoch results;
* aggregate results;
* queries used by reporting.

## `session.py`

Session lifecycle.

Responsibilities:

* start a session;
* expose the current session ID;
* end a session;
* mark a session as failed.

## `experimentplan.py`

Experiment configuration and execution.

Responsibilities:

* represent `ExperimentPlan`;
* create plans;
* execute experiments;
* persist experiment results.

## `export.py`

Reporting.

Responsibilities:

* retrieve persisted experiment information;
* generate CSV;
* generate JSON;
* generate PNG;
* generate Bokeh HTML;
* generate LaTeX;
* generate comparison reports.

---

# 30. Summary

There are two primary commands:

```bash
python -m svhn.main run <config.yaml>
```

and:

```bash
python -m svhn.main export \
    --database <database> \
    --session-id <id> \
    --output <directory>
```

Use `run` when experiments need to be executed.

Use `export` when the results already exist in the database.

The database connects the two workflows:

```text
                    ┌───────────────┐
                    │ YAML          │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │ Training      │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │ SQLite DB     │
                    │               │
                    │ Sessions      │
                    │ Plans         │
                    │ Experiments   │
                    │ Epoch results │
                    │ Scores        │
                    └───────┬───────┘
                            │
                ┌───────────┴───────────┐
                │                       │
                ▼                       ▼
        normal run export       existing session
                                export
                │                       │
                └───────────┬───────────┘
                            ▼
                  ┌───────────────────┐
                  │ Reports           │
                  │                   │
                  │ CSV               │
                  │ JSON              │
                  │ PNG               │
                  │ Bokeh HTML        │
                  │ LaTeX             │
                  └───────────────────┘
```

The key principle is simple:

> **Train once, persist everything needed for analysis, and report as many times as required without retraining.**
___
___