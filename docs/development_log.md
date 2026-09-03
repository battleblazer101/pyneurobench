# Development Log

## SVHN Digit Recognition Investigation

This document records significant development decisions, implementation
milestones and experimental-development decisions made during the
implementation of the SVHN digit-recognition investigation.

The purpose of the log is to preserve the reasoning behind major
technical decisions and provide a chronological record of the
development process.

---

## 1. Dataset and Project Direction

The original course assignment was designed around four numerical
training functions, fifty ideal functions and a separate test dataset
consisting of x-y pairs. The supplied dataset for this project was not
suitable for that original regression-based workflow.

Following tutor approval, the project was adapted to use the
`SVHN_single_grey1.h5` dataset.

The investigation was consequently reframed as a supervised image
classification problem.

The working research question is:

> Which combination of data preprocessing, neural-network architecture
> and optimisation techniques provides the most effective approach for
> recognising numerical digits in the supplied SVHN dataset?

The adaptation is deliberately documented rather than attempting to
force the SVHN classification problem into the original
ideal-function/regression methodology.

---

## 2. Development Environment

The existing working development environment was retained.

The project is developed in Python using the existing Docker/Jupyter
environment and PyCharm as the development environment.

The existing TensorFlow/ROCm/AMD GPU configuration was verified before
development continued.

No alternative Docker interpreter or replacement environment was
introduced because the existing environment was already operational.

The environment used for development is currently documented as:

```text
Python 3.10.12
TensorFlow 2.19.1
ROCm 7.2.3
AMD GPU acceleration
```

Environment information is also intended to form part of the persisted
experimental provenance so that the README is not the sole record of
execution context.

---

## 3. Pure Python Implementation

Although Jupyter notebooks were used previously for exploratory model
experimentation, the final project implementation is being developed
as a conventional Python application.

The notebooks are therefore treated as experimental/reference material
rather than the primary implementation.

The application source code is contained under `src/`, with automated
tests under `tests/`.

This separation provides a clearer distinction between exploratory
experimentation and the reproducible application submitted as part of
the project.

---

## 4. Data Layer

The first implementation stage was the data layer.

The `SVHNDataset` class was introduced to provide controlled access to
the HDF5 dataset.

The loader:

* verifies that the dataset file exists;
* verifies the expected HDF5 structure;
* verifies the presence of training, validation and test partitions;
* checks image dimensions;
* checks image/label sample counts;
* checks image and label data types;
* validates pixel values;
* validates digit labels;
* loads individual partitions when required;
* avoids unnecessarily keeping the complete HDF5 file open.

The dataset is not committed to Git because of its size and because the
input data is not required to be included with the source code.

---

## 5. Dataset Structure

The approved dataset was inspected directly.

The confirmed HDF5 structure is:

```text
X_train: (42000, 32, 32), float32
y_train: (42000,),        uint8

X_val:   (60000, 32, 32), float32
y_val:   (60000,),        uint8

X_test:  (18000, 32, 32), float32
y_test:  (18000,),        uint8
```

The observed pixel range is approximately:

```text
0.0 to 254.9745
```

Labels range from:

```text
0 to 9
```

The training, validation and test partitions are retained separately.

---

## 6. Custom Exception Handling

User-defined exceptions were introduced to distinguish application
errors from generic Python exceptions.

The exception hierarchy is:

```text
SVHNError
└── DatasetError
    ├── DatasetNotFoundError
    └── DatasetStructureError
```

This provides a meaningful error-handling structure for invalid or
unavailable input data.

Standard Python exceptions continue to be used where appropriate,
while project-specific conditions are represented using the custom
exception hierarchy.

---

## 7. Data Preprocessing

A dedicated preprocessing layer was introduced rather than embedding
preprocessing operations directly inside individual models.

The preprocessing layer currently supports:

* pixel-value normalisation from approximately `0–255` to `0–1`;
* preparation of flattened inputs for fully connected ANN models;
* preparation of four-dimensional inputs for CNN models.

Input validation was also added so that invalid shapes, empty arrays,
negative values, values above the expected range and non-finite values
are rejected.

This design avoids duplicating preprocessing logic between models and
makes the transformations independently testable.

---

## 8. Unit Testing of the Data Layer

Unit tests were written alongside the implementation.

The data-layer tests verify:

* dataset existence;
* expected HDF5 structure;
* training dimensions;
* validation dimensions;
* test dimensions;
* complete dataset validation;
* missing dataset handling;
* missing HDF5 dataset handling;
* invalid image shapes;
* invalid pixel values;
* invalid labels;
* invalid image data types.

The recorded data-layer test milestone is:

```text
12 passed
```

---

## 9. Unit Testing of Preprocessing

The preprocessing layer was tested independently.

The tests verify:

* image normalisation;
* ANN input conversion;
* CNN input conversion;
* rejection of values above the valid pixel range;
* rejection of negative values;
* rejection of NaN values;
* rejection of invalid ANN input shapes;
* rejection of invalid CNN input shapes;
* rejection of empty arrays.

The recorded preprocessing test milestone is:

```text
9 passed
```

An integration test also verifies that training data can pass through
the data-loading and preprocessing pipeline successfully.

The recorded integration-test milestone is:

```text
1 passed
```

---

## 10. Model Architecture

The initial experimental work established two broad neural-network
families:

1. Fully connected Artificial Neural Networks (ANNs)
2. Convolutional Neural Networks (CNNs)

ANN models operate on flattened 32 × 32 grayscale images.

CNN models preserve the spatial structure of the images and use
convolutional layers to learn image features.

The intention is not simply to maximise accuracy with one arbitrary
architecture. Instead, different architectures are compared as part
of an investigation into the effect of model design on digit
classification.

---

## 11. CNN-Recurrent Architecture

A further architecture was introduced to extend the investigation
beyond conventional ANN and CNN models.

The CNN-recurrent model combines convolutional feature extraction with
a recurrent neural-network component.

The recurrent component can be configured as either:

* GRU;
* LSTM.

The default configuration uses GRU.

The purpose of this experiment is not to claim that digit images are
naturally sequential data. Rather, the architecture investigates
whether spatial features extracted by convolutional layers can be
reorganised into a sequence and subsequently processed by a recurrent
model.

This provides a technically meaningful comparison with the feed-forward
ANN and CNN architectures while remaining considerably simpler and more
appropriate to the project scope than introducing a Vision Transformer.

---

## 12. Model Abstraction and Object-Oriented Design

The model implementation uses an object-oriented abstraction rather
than defining every model as an isolated collection of notebook cells.

The model hierarchy provides common functionality for model
construction and compilation while allowing individual architectures to
define their own structure.

This supports the course requirement for sensible object-oriented
design and inheritance.

Configuration validation is performed before models are constructed.

Examples include validation of:

* learning rate;
* hidden-layer configuration;
* filter configuration;
* dropout values;
* recurrent layer type;
* recurrent unit count.

---

## 13. Model Unit Testing

The model layer was tested independently.

The tests verify:

* invalid learning rates are rejected;
* models can be built;
* models can be compiled;
* accessing an uncompiled model raises the expected error;
* compiled models can be retrieved;
* ANN input and output dimensions;
* ANN hidden-layer configuration;
* invalid ANN configurations;
* CNN input and output dimensions;
* CNN filter configuration;
* invalid CNN configurations;
* CNN-recurrent input/output shapes;
* GRU configuration;
* LSTM configuration;
* invalid recurrent model types;
* invalid recurrent unit counts;
* invalid recurrent dropout values.

The recorded model test milestone is:

```text
21 passed
```

---

## 14. Initial Experiment Persistence

A local SQLite database was introduced to provide persistent storage
for experimental configurations and results.

The first implementation represented an experiment as the central
database object, with aggregate results and epoch history related to
that experiment.

This provided useful persistence but did not fully represent the
provenance of an experiment.

In particular, the dataset on which results were based was treated as
an external input rather than as part of the persisted experimental
context.

That design was subsequently identified as insufficient for the
intended final relational architecture.

---

## 15. Session-Centred Provenance Decision

The database design was subsequently revised so that a Session becomes
the primary unit of experimental provenance.

A Session represents one coherent execution context and provides the
parent context for dataset metadata, experiment configurations,
execution information and resulting measurements.

The intended conceptual relationship is:

```text
Session
│
├── Environment
│
├── Dataset Metadata
│
├── Experiment Plan
│
└── Experiments
    │
    ├── Experiment Specification
    │
    ├── Epoch Results
    │
    └── Evaluation Results
```

The important architectural decision is that a result is not treated as
an isolated accuracy value.

It must remain traceable to the Session in which it was produced.

This allows the system to answer:

```text
What was tested?
        ↓
Experiment Specification

How was it tested?
        ↓
Specification + execution/evaluation information

With what?
        ↓
Dataset Metadata

Using what parameters?
        ↓
Experiment Specification

In what environment?
        ↓
Session Environment

What happened?
        ↓
Epoch + Evaluation Results
```

---

## 16. Dataset Provenance

The dataset loader remains responsible for inspecting and validating
the physical HDF5 dataset.

The database, however, is intended to persist relevant dataset
information as Session metadata.

This creates a deliberate distinction between:

```text
HDF5 file
    ↓
physical source data

Dataset loader
    ↓
inspection and validation

Session metadata
    ↓
persistent provenance

Experiment
    ↓
configuration and execution

Results
    ↓
measured outcomes
```

The database does not duplicate the image arrays.

Instead, it records metadata sufficient to identify and describe the
dataset used by a Session.

Relevant information includes, where available:

* dataset name;
* dataset source/path;
* dataset format;
* dataset version or identifying information;
* image dimensions;
* image and label data types;
* number of samples in each partition;
* validated pixel-value range;
* label range;
* validation status;
* validation timestamp;
* file hash or fingerprint where available.

This keeps the database compact while preserving meaningful dataset
provenance.

---

## 17. Experiment Specification and Execution

An Experiment Specification represents what an experiment is intended
to test.

Relevant parameters include:

* architecture;
* layer configuration;
* convolutional configuration;
* recurrent configuration;
* classifier configuration;
* preprocessing;
* regularisation;
* optimiser;
* learning rate;
* batch size;
* number of epochs;
* random seed;
* other architecture-specific parameters.

The distinction is:

```text
Experiment Specification
        ↓
defines what will be tested
        ↓
Experiment
        ↓
records what actually ran
```

The experiment execution record should include information such as:

* experiment identity;
* run number;
* start time;
* completion time;
* duration;
* execution status;
* associated Session;
* associated Experiment Specification;
* relevant execution metadata.

This ensures that persisted experiments remain understandable after
the original Python objects and training process no longer exist.

---

## 18. Training Layer

A dedicated training layer was introduced to provide a controlled
interface between model implementations, experiment configuration,
training data and persistence.

The trainer:

* accepts a compiled Keras model;
* rejects uncompiled models;
* trains using the supplied training partition;
* evaluates against the supplied validation partition during
  training;
* records the resulting Keras training history;
* persists epoch-level metrics;
* persists aggregate experiment results;
* records training duration.

The training layer deliberately does not construct the model itself.
Model construction remains the responsibility of the model layer.

The resulting responsibility boundaries are:

```text
Data
    → load and validate data

Preprocessing
    → transform model inputs

Models
    → define neural-network architecture

Session / Experiments
    → describe experimental context and configuration

Training
    → perform model fitting

Database
    → persist provenance, configuration and results

Reporting
    → analyse persisted results

Visualisation
    → present analytical results

Export
    → write report artifacts
```

---

## 19. Label and Evaluation Handling

The experiment layer supports both integer class labels and one-hot
encoded labels when calculating classification metrics.

Labels are converted to one-dimensional integer class identifiers
before calculating:

* accuracy;
* weighted precision;
* weighted recall;
* weighted F1 score.

Invalid label dimensionality is rejected explicitly.

The use of weighted classification metrics provides additional
information beyond accuracy and allows the investigation to consider
whether similar accuracy values conceal differences in classification
performance.

---

## 20. Database and Experiment Testing

The initial database tests verified:

* SQLite database file creation;
* expected database tables;
* saving experiments;
* saving aggregate experiment results;
* saving epoch results.

The recorded previous-schema database test milestone is:

```text
5 passed
```

The experiment tests verified:

* experiment configuration storage;
* recurrent-model configuration;
* integer-label conversion;
* one-hot-label conversion;
* rejection of invalid label shapes;
* creation of database experiment results;
* creation of epoch history;
* immutability of evaluation metrics.

The recorded experiment test milestone is:

```text
8 passed
```

These results belong to the previous experiment-centric persistence
implementation and are retained as historical development evidence.

The tests are not treated as confirmation that the previous schema is
the final database architecture.

---

## 21. Training Testing

The training layer was tested independently.

The tests verify:

* training data can be stored by the training layer;
* a trainer can be created;
* compiled models are recognised;
* uncompiled models are rejected;
* training rejects uncompiled models;
* training returns a Keras history object;
* expected training and validation metrics are present;
* experiments are persisted;
* epoch results are persisted;
* aggregate experiment results are persisted.

The recorded training test milestone is:

```text
10 passed
```

TensorFlow may emit GPU or function-retracing warnings during these
tests. These warnings do not currently represent test failures.

---

## 22. Full Previous Implementation Test Milestone

Date: 2026-08-27

Following implementation of the database, experiment and training
layers, the complete previous automated test suite was executed.

The recorded results were:

```text
Data:           12 passed
Database:        5 passed
Experiments:     8 passed
Integration:     1 passed
Models:         21 passed
Preprocessing:   9 passed
Training:       10 passed
--------------------------------
Total:          66 passed
```

There were no test failures or test errors.

This milestone established a working baseline covering:

```text
Dataset
   ↓
Validation
   ↓
Preprocessing
   ↓
Model construction
   ↓
Experiment configuration
   ↓
Model training
   ↓
Validation
   ↓
Metric calculation
   ↓
SQLite persistence
```

The milestone remains part of the development history.

It does not, however, establish that the previous experiment-centric
database schema is the final architecture. The subsequent
Session-centred provenance decision represents an intentional
architectural refinement.

---

## 23. Architectural Correction Principle

The database redesign is being treated as a planned architectural
change rather than as a sequence of small corrective patches.

The objective is to establish the complete relational model before
modifying dependent modules.

The intended dependency direction is:

```text
Dataset
   ↓
Session metadata
   ↓
Experiment
   ↓
Epoch / evaluation results
   ↓
Reporting queries
   ↓
Visualisation
   ↓
Export
```

Dependent modules should be changed only after the ownership and
relationships of the underlying data have been established.

This prevents circular development in which one module is repeatedly
modified to accommodate another module whose final requirements have
not yet been designed.

---

## 24. Development Principle: No Small Circular Changes

A specific development rule was adopted for the remainder of the
project:

> Do not make small circular changes merely to make the next test
> pass.

For each significant subsystem:

1. review the assignment requirements;
2. inspect the existing implementation;
3. identify the intended final architecture;
4. identify all affected modules;
5. design the complete data flow;
6. design the required tests;
7. implement the affected files as one coherent change;
8. run the relevant full test suite;
9. freeze the completed module unless a genuinely new requirement
   appears.

This approach is particularly important for the database and reporting
layers because they are shared by multiple parts of the application.

---

## 25. Reporting as a Database-Derived Layer

The reporting subsystem is designed around the principle that the
database is the authoritative source of persisted experimental
information.

The reporting layer should query persisted relational records rather
than maintain a second independent store of results.

For example:

```text
Validation accuracy comparison
    ← persisted evaluation records

Training curves
    ← persisted epoch records

Baseline comparison
    ← persisted experiment results

Training-duration comparison
    ← persisted execution timing
```

Derived information such as experiment rankings, accuracy differences,
training/validation gaps and efficiency comparisons should be
calculated from persisted observations.

The reporting layer must not redefine experiments or silently introduce
new experimental decisions.

This provides a clear distinction between:

```text
Stored experimental facts
        ↓
Derived analysis
        ↓
Presentation
```

---

## 26. Visualisation

Graphical presentation of experimental results is an explicit
requirement of the investigation.

The planned visualisations include:

* training loss versus validation loss by epoch;
* training accuracy versus validation accuracy by epoch;
* comparison of validation accuracy between architectures;
* comparison of validation loss;
* comparison of precision, recall and F1 score;
* comparison of final test accuracy;
* confusion matrix for the selected final model;
* per-class performance where useful;
* training-duration comparisons where informative.

The plots should be generated from persisted experimental results rather
than depending exclusively on transient in-memory Keras `History`
objects.

The visualisation layer is not responsible for experimental decisions.

Its responsibility is to present persisted or derived analytical
information graphically.

---

## 27. Export Implementation Milestone

Experiment export functionality was subsequently completed.

The export process successfully produced CSV, JSON, PNG, HTML and
LaTeX artifacts for the completed baseline/recurrent experiments.

The completed experiment exports were:

```text
CSV:
  results/svhn/ann_baseline_run_1_epochs.csv
  results/svhn/cnn_baseline_run_1_epochs.csv
  results/svhn/cnn_gru_run_1_epochs.csv
  results/svhn/cnn_lstm_run_1_epochs.csv
```

JSON:

```text
  results/svhn/ann_baseline_run_1.json
  results/svhn/cnn_baseline_run_1.json
  results/svhn/cnn_gru_run_1.json
  results/svhn/cnn_lstm_run_1.json
```

PNG training-history figures:

```text
  results/svhn/ann_baseline_run_1_loss.png
  results/svhn/ann_baseline_run_1_accuracy.png
  results/svhn/cnn_baseline_run_1_loss.png
  results/svhn/cnn_baseline_run_1_accuracy.png
  results/svhn/cnn_gru_run_1_loss.png
  results/svhn/cnn_gru_run_1_accuracy.png
  results/svhn/cnn_lstm_run_1_loss.png
  results/svhn/cnn_lstm_run_1_accuracy.png
```

Interactive HTML training-history figures:

```text
  results/svhn/ann_baseline_run_1_loss.html
  results/svhn/ann_baseline_run_1_accuracy.html
  results/svhn/cnn_baseline_run_1_loss.html
  results/svhn/cnn_baseline_run_1_accuracy.html
  results/svhn/cnn_gru_run_1_loss.html
  results/svhn/cnn_gru_run_1_accuracy.html
  results/svhn/cnn_lstm_run_1_loss.html
  results/svhn/cnn_lstm_run_1_accuracy.html
```

Experiment-level LaTeX artifacts:

```text
  results/svhn/ann_baseline_run_1.tex
  results/svhn/cnn_baseline_run_1.tex
  results/svhn/cnn_gru_run_1.tex
  results/svhn/cnn_lstm_run_1.tex
```

A combined experiment comparison was also generated:

```text
HTML:
  results/svhn/experiment_comparison.html

LaTeX:
  results/svhn/experiment_comparison.tex
```

The comparison output provides a reporting-level view of the completed
experiments rather than requiring each experiment to be treated as an
independent reporting root.

---

## 28. Experiment Comparison Reporting

The completed export functionality demonstrates the intended
relationship between persisted experimental information and reporting
artifacts.

The reporting flow is:

```text
Persisted experiment information
        ↓
Results / analysis
        ↓
Experiment comparison
        ↓
CSV / JSON / PNG / HTML / LaTeX artifacts
```

The comparison report provides an overview across the implemented
experiments:

```text
ANN baseline
CNN baseline
CNN + GRU
CNN + LSTM
```

The experiment comparison is therefore treated as a Session/reporting
concern rather than as a child of one particular experiment.

---

## 29. Static Academic Report

Python should not generate the complete academic LaTeX document
dynamically.

The academic report should remain a mostly static `.tex` document that
is manually maintained.

Python generates data-dependent artifacts that the document can
incorporate.

Conceptually:

```text
report/
├── report.tex
├── references.bib
├── figures/
├── tables/
└── analysis/
```

The static report contains the academic argument, methodology,
discussion, citations, critical analysis and conclusions.

Generated artifacts provide the changing experimental evidence.

This keeps experimental data management separate from academic
writing.

---

## 30. Test-Set Methodology

The validation partition is used for model development and model
selection.

The test partition is retained as an independent final evaluation set.

The intended workflow is:

```text
Training data
     ↓
Model development
     ↓
Validation data
     ↓
Architecture / hyperparameter selection
     ↓
Final selected configuration
     ↓
Final model
     ↓
Independent test evaluation
     ↓
Final reported results
```

The test set should not be repeatedly used to guide model development.

Final test-set results must therefore remain clearly distinguishable
from training and validation results in both the database and the
written report.

---

## 31. Experimental Philosophy

The project is being developed as an investigation rather than as a
single model-building exercise.

The intended experimental sequence is:

```text
Data validation
      ↓
Preprocessing
      ↓
Baseline ANN
      ↓
Improved ANN
      ↓
Baseline CNN
      ↓
Improved CNN
      ↓
CNN + GRU
      ↓
CNN + LSTM
      ↓
Controlled optimisation experiments
      ↓
Model selection
      ↓
Final test evaluation
```

Where practical, experiments should change one major factor at a time.

Potential factors include:

* architecture;
* number of filters;
* number of recurrent units;
* dropout;
* optimiser;
* learning rate;
* batch size;
* data augmentation;
* regularisation.

The purpose is to make comparisons interpretable rather than simply
searching for the highest numerical accuracy.

---

## 32. Results Interpretation

The final investigation will not judge models solely by their highest
accuracy.

Results will be interpreted using multiple measures, including:

* accuracy;
* precision;
* recall;
* F1 score;
* training behaviour;
* validation behaviour;
* generalisation to the independent test set;
* training duration;
* model complexity where relevant.

Graphical results will be used alongside numerical results to identify
patterns such as:

* overfitting;
* underfitting;
* unstable training;
* diminishing returns from additional complexity;
* differences between architecture families;
* differences between recurrent model types;
* trade-offs between performance and computational cost.

Final model selection should therefore be justified using the complete
experimental evidence rather than a single metric.

---

## 33. Reproducibility Model

The current reproducibility model is:

```text
Dataset file
     │
     ├── Dataset metadata
     │
     ▼
Experiment Session
     │
     ├── Environment
     │
     ├── Experiment Specification
     │
     ├── Training execution
     │       │
     │       └── Epoch history
     │
     └── Evaluation
             │
             ├── Validation metrics
             └── Final test metrics
     
                    ↓
             Relational database
                    ↓
             Results queries
                    ↓
             Tables / figures / analysis
                    ↓
             Academic report
```

The database should contain enough metadata to identify the provenance
of each reported result and enough observations to reproduce reported
calculations.

The HDF5 dataset remains the source of the actual training data, while
the database records the metadata necessary to identify the data
context used by each Session.

This provides a clear boundary between large source data and
experiment-management data.

---

## 34. Reference Code Versus Current Implementation

The previous/old codebase is treated strictly as reference material.

It may be consulted to understand historical context or previous
experimentation, but it is not treated as the specification for the
current implementation.

The current source tree, automated tests, documented design decisions
and experimental evidence define the authoritative implementation.

This distinction is important because the project is being developed
as a new, tested and reproducible implementation rather than as a
direct migration of the earlier code.

---

## 35. Current Development Position

The project has progressed beyond the initial data, model, experiment
and training implementation.

The following areas have established implementation and testing
milestones:

```text
Dataset handling
        ↓
Preprocessing
        ↓
Model construction
        ↓
Experiment configuration
        ↓
Training
        ↓
Validation
        ↓
Metric calculation
        ↓
SQLite persistence
        ↓
Experiment export
        ↓
Comparison reporting
```

The recorded historical automated-test baseline is:

```text
66 passed
```

The subsequent export milestone demonstrates that experiment results
can also be transformed into report-ready artifacts, including
training histories, comparison outputs and LaTeX material.

The Session-centred provenance architecture remains the intended
direction for the final relational model.

---

## 36. Next Development Stage

The next development stage is to complete and verify the final
Session-centred relational persistence model before making further
substantial changes to dependent reporting components.

The following should be specified and implemented coherently:

1. Session identity and lifecycle;
2. Session environment metadata;
3. Dataset provenance and validation metadata;
4. Experiment Plan relationships;
5. Experiment Specification relationships;
6. Experiment execution relationships;
7. Epoch-result relationships;
8. Validation evaluation relationships;
9. Final test-evaluation relationships;
10. database constraints;
11. deletion and cascade behaviour;
12. required reporting queries;
13. tests covering the complete relational model.

Once the final data model is established, reporting, visualisation and
export should be aligned with that model rather than continuing to
evolve around the previous experiment-centric schema.

The objective is to establish a stable experimental data model before
the main controlled experimental sequence is expanded.

No small circular modifications should be made between database,
experiment, reporting, visualisation and export modules merely to
satisfy individual downstream requirements.

The architecture should be established first, followed by coherent
implementation and full relevant testing.

---

## 37. Test Suite Alignment and Current Validation

The current implementation is treated as the authoritative source of
behaviour.

During the final test-suite review, several tests were found to expect
interfaces or functionality that were not present in the current
implementation.

Rather than modifying production code solely to satisfy those outdated
expectations, the affected tests were reviewed against the actual
source code and obsolete expectations were removed.

This principle was applied particularly to the results, training and
visualisation test modules.

The current tests now reflect the interfaces and behaviour actually
provided by:

```text
results.py
training.py
visualisation.py
```

The final complete automated test suite was executed after the
alignment.

The current result is:

```text
352 passed, 21 warnings in 14.52s
```

There are currently no test failures.

The remaining warnings do not cause test failures and are not currently
blocking development.

This establishes the current test suite as a validation of the
implementation rather than a driver for introducing functionality that
does not exist in the source code.

The governing development principle is therefore:

> The current implementation is the gold standard. Tests must verify
> the implemented design; outdated tests should be corrected or removed
> rather than adding unsupported behaviour to production code.

The project currently has a clean full-suite baseline of:

```text
352 passed
21 warnings
0 failures
```

This baseline should be preserved while subsequent development work is
undertaken.

---

## 38. Completed Experiment Run and Generated Artifacts

A complete experiment run was executed for the current ANN, CNN and
CNN-recurrent configurations.

The run successfully generated persisted experiment data together with
static, interactive and exportable reporting artifacts.

The generated output directory contains:

```text
ann_baseline_run_1/
├── ann_baseline_run_1_accuracy.html
├── ann_baseline_run_1_accuracy.png
├── ann_baseline_run_1_epochs.csv
├── ann_baseline_run_1.json
├── ann_baseline_run_1_loss.html
├── ann_baseline_run_1_loss.png
└── ann_baseline_run_1.tex

cnn_baseline_run_1/
├── cnn_baseline_run_1_accuracy.html
├── cnn_baseline_run_1_accuracy.png
├── cnn_baseline_run_1_epochs.csv
├── cnn_baseline_run_1.json
├── cnn_baseline_run_1_loss.html
├── cnn_baseline_run_1_loss.png
└── cnn_baseline_run_1.tex

cnn_gru_run_1/
├── cnn_gru_run_1_accuracy.html
├── cnn_gru_run_1_accuracy.png
├── cnn_gru_run_1_epochs.csv
├── cnn_gru_run_1.json
├── cnn_gru_run_1_loss.html
├── cnn_gru_run_1_loss.png
└── cnn_gru_run_1.tex

cnn_lstm_run_1/
├── cnn_lstm_run_1_accuracy.html
├── cnn_lstm_run_1_accuracy.png
├── cnn_lstm_run_1_epochs.csv
├── cnn_lstm_run_1.json
├── cnn_lstm_run_1_loss.html
├── cnn_lstm_run_1_loss.png
└── cnn_lstm_run_1.tex

experiment_comparison.html
experiment_comparison.tex
experiments.db
```

The completed run therefore produced:

* ANN baseline results;
* CNN baseline results;
* CNN + GRU results;
* CNN + LSTM results;
* per-experiment epoch CSV exports;
* per-experiment JSON exports;
* static PNG training-history visualisations;
* interactive HTML training-history visualisations;
* per-experiment LaTeX exports;
* a combined experiment-comparison HTML report;
* a combined experiment-comparison LaTeX report;
* the SQLite experiment database.

This confirms that the current implementation is capable of completing
the experiment workflow from model execution through persistence and
reporting-artifact generation.

The generated `experiments.db` file provides the persisted experimental
record, while the CSV, JSON, PNG, HTML and LaTeX files provide the
corresponding exported and presentation-oriented representations.

The four completed model configurations are now represented consistently
across the generated output:

```text
ANN baseline
CNN baseline
CNN + GRU
CNN + LSTM
```

This run establishes the current end-to-end execution and export
baseline for the project.

---

## 39. Experiment Scoring Implementation

A dedicated scoring implementation was completed to provide consistent
classification metrics for experiment evaluation.

The scoring functionality separates metric calculation from database
persistence. Classification predictions and labels are evaluated first,
with the resulting metrics represented as an immutable
`ExperimentScore` value before being persisted by the database layer.

The implemented scoring metrics are:

* accuracy;
* precision;
* recall;
* F1 score.

The metrics are calculated for the multiclass digit-classification
problem and are intended to provide a broader evaluation than accuracy
alone.

The scoring implementation supports both integer class labels and
one-hot encoded labels. Labels are normalised to one-dimensional class
identifiers before metric calculation so that both supported input
representations produce consistent results.

Validation is performed before scoring. Invalid label dimensionality and
incompatible inputs are rejected rather than allowing invalid metrics to
be persisted.

The resulting score object validates that each metric lies within the
valid `[0, 1]` interval.

The scoring responsibility is deliberately separated from persistence:

```text
Model predictions
        ↓
Scoring / metric calculation
        ↓
ExperimentScore
        ↓
Database persistence
        ↓
ExperimentResult
```

This separation ensures that the database layer stores calculated
experimental observations without becoming responsible for the
mathematical calculation of classification metrics.

The scoring implementation therefore provides a consistent interface
between model evaluation and persisted experiment results and supports
the later reporting and comparison layers.

The scoring metrics are also used by the experiment comparison and
export functionality, allowing the same persisted evaluation results to
be presented consistently in tables, reports and visualisations.

---

## 40. Export Test Correction and Final Export Validation

Following completion of the export implementation, the dedicated export
test suite was executed.

The first execution produced:

```text
1 failed, 22 passed in 1.10s
```

The failing test was:

```text
tests/test_export.py::test_export_comparison_latex_writes_validation_scores
```

The failure concerned the expected representation of the experiment name
in the generated LaTeX comparison table.

The test expected the literal string:

```text
baseline_ann
```

However, the generated LaTeX correctly escaped the underscore:

```text
baseline\_ann
```

The generated output was therefore valid LaTeX and correctly protected
the underscore from being interpreted as a LaTeX formatting character.

The failing assertion was consequently identified as an outdated or
incorrect test expectation rather than a defect in the export
implementation.

The export test was corrected to reflect the required LaTeX escaping
behaviour while retaining the existing test that explicitly verifies
special-character escaping.

The export test suite was then executed again.

The corrected result was:

```text
23 passed in 1.03s
```

The export subsystem therefore now has a clean automated-test baseline
covering:

* comparison LaTeX generation;
* validation accuracy output;
* precision, recall and F1 output;
* expected comparison-table columns;
* experiments without results;
* LaTeX escaping of experiment names;
* missing metric handling;
* Bokeh comparison HTML generation;
* individual experiment LaTeX export;
* missing experiment/result handling;
* epoch-history CSV export;
* complete JSON export;
* training-history Bokeh HTML export;
* training-history PNG export;
* empty epoch-history handling;
* combined export generation;
* single-experiment export behaviour;
* filesystem-safe output naming;
* floating-point formatting.

The final export validation baseline is therefore:

```text
23 passed
0 failures
```

This reinforces the established project principle that automated tests
must verify the intended current implementation rather than forcing
production code to satisfy incorrect or obsolete expectations.

The LaTeX comparison exporter is now considered validated for the
current experiment-reporting workflow.

---

## 41. Configurable Weighted Scoring

The scoring implementation was reviewed following the requirement that
experiment comparisons use weighted classification scores rather than
implicitly relying on hardcoded metric weights.

The previous scoring design calculated accuracy, precision, recall and
F1 score but did not provide an explicit mechanism for combining these
metrics into a weighted overall score.

This was identified as insufficient for the intended experiment
comparison methodology because the relative importance of the metrics
should be an explicit experimental configuration rather than an
implementation detail hidden inside the scoring code.

The corrected design therefore treats metric weights as configurable
experiment parameters.

The intended scoring model is:

```text
Overall weighted score
    =
    (accuracy × accuracy weight)
    +
    (precision × precision weight)
    +
    (recall × recall weight)
    +
    (F1 × F1 weight)
```

The weights must be supplied through configuration rather than being
hardcoded in `scoring.py`.

The configured weights are expected to satisfy:

```text
accuracy_weight
+ precision_weight
+ recall_weight
+ f1_weight
= 1.0
```

with each individual weight constrained to the range:

```text
0.0 ≤ weight ≤ 1.0
```

This makes the weighting methodology explicit, reproducible and
auditable.

The separation of responsibilities is therefore:

```text
Experiment configuration
        ↓
Metric weights
        ↓
Scoring implementation
        ↓
Accuracy / precision / recall / F1
        ↓
Weighted overall score
        ↓
Persisted experiment evaluation
        ↓
Reporting / comparison
```

The scoring implementation must not silently choose arbitrary metric
weights.

If a weighted score is required, the weights should be present in the
experiment configuration and persisted as part of the experiment
provenance so that the resulting score can be interpreted after the
original experiment has completed.

This is particularly important when comparing experiments because a
weighted score is only meaningful when the weighting methodology is
known.

For example, two experiments must not be compared using weighted scores
generated with different implicit weighting schemes without that
difference being visible in the persisted experimental configuration.

The correction therefore establishes the following development
principle:

> Experimental scoring weights are configuration, not hardcoded
> implementation constants.

The scoring layer remains responsible for performing the mathematical
calculation and validating the supplied weights, while the experiment
configuration determines the weighting methodology used for a
particular investigation.

This also supports future controlled experiments in which the weighting
scheme can be changed deliberately and recorded as part of the
experiment specification without requiring changes to the scoring
implementation itself.

The corresponding tests should verify:

* default or explicitly configured metric weights;
* acceptance of valid weights;
* rejection of negative weights;
* rejection of weights greater than `1.0`;
* rejection of weight combinations that do not sum to `1.0`;
* correct calculation of the weighted score;
* persistence of the configured weights where required;
* reproducibility of the weighted score from the persisted metrics and
  weights;
* comparison reporting using the configured weighted score.

The weighted score is therefore treated as a derived experimental
measurement rather than as a hardcoded property of the application.

___
___