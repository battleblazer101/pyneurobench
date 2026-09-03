# HOWTO: Running and Exporting SVHN Experiments

## 1. Overview

The SVHN application supports two related workflows:

1. **Run a new experiment plan**

   * Load the SVHN dataset.
   * Create a database.
   * Start a database session.
   * Create experiment plans.
   * Execute the experiments.
   * Persist all results.
   * End the session.
   * Export the experiment results.

2. **Export an existing session**

   * Open an existing database.
   * Select one or more previously completed sessions.
   * Export their experiments and comparison results.
   * No training is performed.

The database is deliberately created and retained at the application level. This is important because the database is required not only during training, but also by the reporting and export functionality.

---

# 2. Running Experiments

The main application entry point is:

```text
python -m svhn.main run <configuration.yaml>
```

For example:

```text
python -m svhn.main run config.yaml
```

The YAML configuration contains the dataset, output directory and experiment definitions.

A basic configuration has this structure:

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

## 2.1 Experiment names are required

Every experiment must have a meaningful name.

Do not rely on the database experiment ID as the primary human-readable identifier.

For example:

```yaml
name: ANN (params)
```

or:

```yaml
name: CNN (3x3 filters)
```

or:

```yaml
name: CNN + GRU (128 units)
```

The name is used throughout reporting and exporting, including generated filenames, charts and comparison tables.

The database ID remains the stable internal identifier.

---

# 3. Experiment Plans and Experiments

An `ExperimentPlan` represents the configuration that should be executed.

Once the plan is executed, the database contains an actual experiment record.

The distinction is important:

```text
ExperimentPlan
    |
    | execute
    v
Experiment
    |
    +-- EpochResult
    |
    +-- ExperimentResult
```

The exporter does not export an `ExperimentPlan` object as a standalone report.

Instead, it exports the stored experiments and uses the associated plan information where necessary to provide configuration metadata such as:

* experiment name
* architecture
* optimizer
* learning rate
* batch size
* epoch count
* dropout
* recurrent type
* scoring configuration

This means the exported experiment report contains both the persisted experiment information and the configuration needed to understand that experiment.

---

# 4. Database and Sessions

The database is created once for the application run:

```python
database = create_database(
    output_path,
)
```

The same database instance is then passed to the components that need it:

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

The database should therefore **not** be treated as a global singleton.

Keeping the database instance at the application level has an important advantage: the same database connection/context is available to the session manager, experiment manager, executor and exporter.

The application owns the database lifecycle:

```python
database = create_database(output_path)

try:
    ...
finally:
    database.dispose()
```

---

# 5. Sessions

A complete application run is represented by a database session.

The session is started before experiment plans are created:

```python
session = session_manager.start(
    name="svhn",
)

session_id = session.session_id
```

The session ID is then passed to the experiment-plan manager:

```python
plan_manager = ExperimentPlanManager(
    database=database,
    session_id=session_id,
)
```

After all experiments and exports have completed successfully:

```python
session_manager.end()
```

If an exception occurs:

```python
session_manager.fail()
```

The session therefore represents the complete application execution rather than an individual experiment.

---

# 6. Exporting Experiment Results During a Run

After all experiments have completed, their IDs are collected:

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
exporter = ExperimentExporter(
    database=database,
    output_path=output_path,
)

export_paths = exporter.export_all(
    experiment_ids=experiment_ids,
)
```

This ensures that the export contains exactly the experiments executed during the current run.

The exporter can generate:

* CSV
* JSON
* PNG
* Bokeh HTML
* LaTeX

It also generates comparison reports for the selected experiments.

---

# 7. Comparison Reports

Comparison reports operate on the selected experiment IDs.

The comparison includes the persisted classification scores:

* Test accuracy
* Precision
* Recall
* F1 score

For example:

```text
Model                  Run    Accuracy    Precision    Recall    F1
----------------------------------------------------------------------
ANN (params)             1      0.5643       0.6101    0.5643  0.5680
CNN (params)             1      0.8942       0.8947    0.8942  0.8941
CNN (larger)             1      0.9152       0.9163    0.9152  0.9153
CNN + GRU                1      0.9159       0.9168    0.9159  0.9159
```

Comparison output should be available in:

* PNG
* Bokeh HTML
* LaTeX

The comparison therefore provides both a visual and publication-friendly representation of the scoring results.

---

# 8. Scoring

The scoring strategy is configured per experiment:

```yaml
scoring_average: weighted
```

Supported values are:

```text
macro
micro
weighted
```

The selected strategy is persisted with the experiment plan and is used when calculating:

* precision
* recall
* F1 score

The scoring results are then persisted in `ExperimentResult`.

This is important because reporting should use the values stored in the database rather than recalculating them during export.

---

# 9. Exporting an Existing Session

Training is not required in order to export existing results.

If the database already contains completed experiments, the exporter can retrieve them directly.

The basic workflow is:

```text
database
   |
   +-- sessions
          |
          +-- session 1
          |     +-- experiment 1
          |     +-- experiment 2
          |
          +-- session 2
                +-- experiment 3
                +-- experiment 4
```

The export application therefore needs to:

1. Know where the database is.
2. Retrieve the available sessions.
3. Allow the user to select a session.
4. Obtain the selected session ID.
5. Export all experiments belonging to that session.

---

# 10. Database Location for Session Export

Session export requires an explicit database path.

For example:

```text
output/experiments.db
```

The exporter should not need the original training configuration or dataset.

The database is the source of truth for already completed experiments.

Therefore:

```text
Training export:
YAML -> dataset -> training -> database -> export

Existing-session export:
database -> session selection -> export
```

The second workflow does not load the SVHN dataset and does not perform any training.

---

# 11. Output Directory for Session Export

Session export should also have its own output directory.

For example:

```text
exports/session-3/
```

This prevents a reporting/export operation from overwriting the original experiment output.

A useful command-line interface is therefore conceptually:

```text
python -m svhn.main export \
    --database output/experiments.db \
    --session-id 3 \
    --output exports/session-3
```

The export command can then resolve all experiments belonging to session `3` and pass their IDs to `ExperimentExporter`.

---

# 12. Selecting Sessions

Before exporting, the application can list the sessions stored in the database.

Conceptually:

```text
Available sessions:

ID    Name    Status       Started
-----------------------------------------------
1     svhn    completed    2026-08-31 14:20
2     svhn    completed    2026-09-01 10:05
3     svhn    completed    2026-09-02 09:14
```

The user selects the session ID:

```text
Session ID: 3
```

The application then retrieves the experiments belonging to that session:

```python
experiments = database.get_session_experiments(
    session_id,
)

experiment_ids = [
    experiment.id
    for experiment in experiments
]
```

These IDs are passed directly to the exporter:

```python
exporter.export_all(
    experiment_ids=experiment_ids,
)
```

This keeps the exporter focused on exporting data rather than handling user interaction or session selection.

---

# 13. Why Session IDs Are Better Than Experiment IDs for This Workflow

A session represents one complete application run.

Therefore, exporting by session naturally groups together:

* all experiments from the run
* their epoch histories
* their aggregate scores
* their experiment configurations
* their comparison results

This is preferable to manually entering a long list of experiment IDs.

The internal relationship is:

```text
Session
   |
   +-- Experiment 1
   +-- Experiment 2
   +-- Experiment 3
   +-- Experiment 4
```

The export command only needs the session ID.

---

# 14. Existing Results Do Not Need Retraining

If the database already contains the complete information, there is no reason to run the experiments again.

For example, if the database already contains:

```text
Experiment 1
  train accuracy:      0.5686
  validation accuracy: 0.5673
  test accuracy:       0.5643
  precision:           0.6101
  recall:              0.5643
  F1:                  0.5680

Experiment 2
  train accuracy:      0.9638
  validation accuracy: 0.9429
  test accuracy:       0.8942
  precision:           0.8947
  recall:              0.8942
  F1:                  0.8941

Experiment 3
  train accuracy:      0.9681
  validation accuracy: 0.9523
  test accuracy:       0.9152
  precision:           0.9163
  recall:              0.9152
  F1:                  0.9153

Experiment 4
  train accuracy:      0.9607
  validation accuracy: 0.9472
  test accuracy:       0.9159
  precision:           0.9168
  recall:              0.9159
  F1:                  0.9159
```

then the reporting pipeline can operate entirely from the persisted database.

No dataset loading or model execution is necessary.

---

# 15. Recommended Architecture

The overall application structure is:

```text
main.py
   |
   +-- run
   |     |
   |     +-- load YAML
   |     +-- create Database
   |     +-- start Session
   |     +-- create ExperimentPlans
   |     +-- execute Experiments
   |     +-- persist Results
   |     +-- export Results
   |     +-- end Session
   |
   +-- export
         |
         +-- open Database
         +-- list Sessions
         +-- select Session
         +-- get Experiment IDs
         +-- ExperimentExporter
         +-- generate reports
```

The important separation is:

```text
Database
    = persistence

SessionManager
    = session lifecycle

ExperimentPlanManager
    = experiment configuration

ExperimentExecutor
    = training/execution

ExperimentExporter
    = reporting/export

main.py
    = orchestration
```

This keeps `main.py` responsible for coordinating the application without moving database ownership into individual components.

---

# 16. Key Principle

The database is the authoritative source for completed experiment results.

Once an experiment has finished successfully, reporting should be possible without rerunning it.

That gives the application two clean modes:

```text
RUN
    YAML
      ↓
    Train
      ↓
    Database
      ↓
    Export


EXPORT
    Database
      ↓
    Session selection
      ↓
    Experiment selection
      ↓
    Export
```

This means experiments can be trained once and reported or re-exported as many times as necessary.
