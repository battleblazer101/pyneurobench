# SVHN Digit Recognition Investigation

## Overview

This project investigates the application of neural-network techniques to digit recognition using the `SVHN_single_grey1.h5` dataset.

The investigation examines how data preprocessing, neural-network architecture, regularisation and optimisation affect digit-classification performance.

The implementation is developed as a pure Python application. An existing Jupyter notebook is used separately as experimental/reference material during development but is not required to execute the final application.

---

## Research Question

**Which combination of data preprocessing, neural-network architecture and optimisation techniques provides the most effective approach for recognising numerical digits in the supplied SVHN dataset?**

The investigation compares fully connected neural networks, convolutional neural networks and CNN-recurrent architectures.

Additional experiments investigate the effect of selected preprocessing, regularisation and optimisation techniques.

---

## Experimental Provenance

A central design principle of the project is:

> **A result is only meaningful when its experimental context is preserved.**

The system must therefore retain sufficient information to answer:

> **What was tested?**

> **How was it tested?**

> **With what was it tested?**

> **Using what parameters?**

> **In what environment?**

Experimental provenance is **Session-based**.

A Session is the top-level context connecting the execution environment, dataset, experiment plan, experiments and resulting measurements.

Conceptually:

```text
Session
│
├── Environment
│
├── Dataset Metadata
│
├── Experiment Plan
│     │
│     └── Experiment Specifications
│
└── Experiments
      │
      ├── Epoch Results
      │
      └── Evaluation Results
```

This means that a result is not treated as an isolated accuracy value.

Instead, the result can be traced back to the Session in which it was produced.

---

## What the System Records

The experimental record is designed to preserve five core aspects of the investigation.

### What was tested?

The Experiment Plan and Experiment Specification identify the experimental treatment.

This includes the architecture and the intended configuration of the model.

### How was it tested?

The Experiment Specification, training configuration, evaluation procedure and execution information describe how the experiment was conducted.

### With what was it tested?

The Session is associated with Dataset Metadata describing the physical/source dataset used for the investigation.

### Using what parameters?

The Experiment Specification explicitly records the parameters relevant to the experiment.

Examples include:

```text
architecture
layers
filters
kernel size
pooling
recurrent type
recurrent units
return_sequences
use_cudnn
classifier configuration
dropout
regularisation
preprocessing
optimizer
learning rate
batch size
epochs
random seed
```

The system does not rely on reconstructing these values from a trained model after execution.

### In what environment?

The Session records the relevant execution environment, including:

```text
Python version
TensorFlow version
relevant package versions
operating-system information
GPU availability
GPU usage
GPU/device information
project/application version
random seed configuration
```

This allows results to retain their execution context.

---

## YAML-Driven Experiments

The Experiment Plan is represented through YAML configuration.

Model architecture parameters that constitute experimental choices are configured in YAML rather than unnecessarily hard-coded into Python source code.

For example:

```yaml
- name: "CNN GRU"
  architecture: "CNN_GRU"

  convolution:
    filters: [32, 64]
    kernel_size: 3
    pooling: 2

  recurrent:
    type: "gru"
    units: 128
    return_sequences: false
    use_cudnn: false

  classifier:
    units: 128
    activation: "relu"
    dropout: 0.25

  optimizer: "Adam"
  learning_rate: 0.001
  batch_size: 128
  epochs: 20
```

The Python model factory interprets this configuration and constructs the requested Keras model.

This provides a clear separation:

```text
YAML
  ↓
Experiment Specification
  ↓
Model construction
  ↓
Training
  ↓
Results
```

### Multiple Experiments Using the Same Architecture

The same architecture may be used by any number of experiments.

Each experiment has its own independent configuration.

For example:

```text
CNN
 ├── CNN Baseline
 ├── CNN Increased Capacity
 └── CNN Higher Dropout
```

or:

```text
CNN GRU
 ├── CNN GRU Baseline
 ├── CNN GRU Larger
 └── CNN GRU Different Learning Rate
```

The architecture therefore identifies the model family, while the experiment name and configuration identify the particular experimental treatment.

No Python source-code change is required simply because another experiment uses different YAML parameters.

---

## Dataset

The project uses the tutor-approved:

```
SVHN_single_grey1.h5
```

The dataset contains:

```
42,000 training images
60,000 validation images
18,000 test images
32 × 32 grayscale images
10 digit classes (0–9)
```

The training, validation and test partitions are retained separately and are not combined.

The dataset is not included in the Git repository.

---

## Dataset Provenance

Dataset information forms part of the persisted provenance of an experimental Session.

The HDF5 file remains the physical source dataset, while the database stores metadata describing the dataset used by the Session.

This can include:

```
dataset identity;
source/path;
file or dataset format;
dataset version or equivalent identifying information;
file/hash/fingerprint information where available;
image dimensions;
image and label data types;
partition sizes;
validated value ranges;
validation status;
validation timestamp;
other validated structural characteristics.
```

The database does not duplicate the complete image dataset.

The relationship is:

```text
Session
   ↓
Dataset Metadata
```

This design allows experimental results to be traced back to the dataset context in which they were produced.

---

## Methodology

The investigation uses the following general workflow:

```
Validate the supplied HDF5 dataset.
Analyse the image and label characteristics.
Create a persisted experimental Session.
Capture and persist the execution environment.
Store dataset provenance and validation metadata.
Create an Experiment Plan.
Define explicit Experiment Specifications in YAML.
Apply reproducible preprocessing.
Establish fully connected neural-network baselines.
Establish convolutional neural-network baselines.
Investigate CNN-recurrent architectures.
Conduct controlled experiments involving selected preprocessing, regularisation and optimisation techniques.
Execute the defined experiments.
Persist epoch-level training results.
Evaluate completed experiments using the appropriate validation or final test partition.
Compare models using the independent validation partition.
Select the final model using predefined evaluation criteria.
Evaluate the selected model on the test partition.
Persist configurations, execution metadata, metrics and evaluation results.
Generate Session-based analytical reports and experiment listings from persisted data.
Generate graphical and tabular reporting artifacts.
Analyse the results critically in the written report.
```

The test partition is reserved for final evaluation and is not used for model selection.

---

## Session

A Session is the primary unit of experimental provenance.

It represents the context of an experimental investigation rather than an individual model run.

Conceptually:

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
```

The Session records the shared context required to interpret its experiments.

This includes the dataset and execution environment.

The Session therefore provides the answer to:

```
In what context was this investigation performed?
```

---

## Experiment Plan

An Experiment Plan represents the collection of experiments that the investigation intends to perform.

For example:

```text
Session
   ↓
Experiment Plan
   ├── ANN baseline
   ├── improved ANN
   ├── CNN baseline
   ├── improved CNN
   ├── CNN + GRU
   ├── CNN + LSTM
   └── controlled optimisation experiments
```

Each planned experiment has an explicit Experiment Specification.

The plan therefore determines what will be tested.

The same architecture can appear multiple times in the plan, with each occurrence having its own configuration.

The system does not infer the experimental plan from previously generated results.

---

## Experiment Specification

An Experiment Specification defines exactly what a particular experiment is intended to test.

The specification is represented externally through YAML configuration.

It contains the relevant experimental parameters, such as:

```
architecture;
layer configuration;
convolutional configuration;
recurrent configuration;
recurrent type;
recurrent units;
return_sequences;
use_cudnn;
classifier configuration;
preprocessing;
regularisation;
optimiser;
learning rate;
batch size;
number of epochs;
random seed;
other architecture-specific or treatment-specific parameters.
```

The exact parameter set can vary between architecture families.

For example, a CNN-GRU experiment requires recurrent parameters that are not relevant to a conventional CNN.

The Experiment Specification is therefore the authoritative record of:

```
What was tested and using what parameters?
```

---

## Model Construction

The model layer is responsible for constructing neural-network architectures from Experiment Specifications.

The model implementation provides reusable architecture construction logic for:

```
ANN;
CNN;
CNN-GRU;
CNN-LSTM.
```

The model layer should not contain experimental choices that belong in YAML.

For example, recurrent configuration such as:

```yaml
recurrent:
  type: "gru"
  units: 128
  return_sequences: false
  use_cudnn: false
```

is an experiment parameter.

The model factory reads these values and passes them to the appropriate Keras recurrent layer.

This allows the same application code to be used with different configurations and execution environments.

---

## Experiment

An Experiment represents the actual execution of an Experiment Specification within a Session.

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

An Experiment records execution information such as:

```
experiment identity;
run number;
start time;
completion time;
duration;
execution status;
relevant execution metadata;
associated Session;
associated Experiment Specification.
```

A persisted Experiment must remain understandable after the original in-memory Python objects no longer exist.

---

## Results

The project distinguishes between training results and evaluation results.

### Epoch Results

Epoch Results record the training history produced during an Experiment.

They include, where available:

```
epoch number;
training loss;
validation loss;
training accuracy;
validation accuracy;
epoch duration.
```

### Evaluation Results

Evaluation Results record measured performance produced by an Experiment.

They may include:

```
training accuracy;
validation accuracy;
training loss;
validation loss;
test accuracy;
precision;
recall;
F1 score;
other explicitly defined evaluation metrics.
```

Results are outcomes.

They must not be confused with the parameters that produced them.

The provenance relationship is:

```text
Session
   ↓
Experiment Specification
   ↓
Experiment
   ↓
Results
```

---

## Database and Reporting

SQLite and SQLAlchemy are used to persist the structured experimental record.

The database is the authoritative source for:

```
Session metadata;
environment metadata;
dataset provenance;
Experiment Plans;
Experiment Specifications;
Experiment execution information;
epoch-level metrics;
validation results;
final test evaluation;
other persisted experimental metadata.
```

The reporting layer does not maintain a second independent store of results.

Instead:

```text
Database
    ↓
Reporting / Analysis
    ↓
Visualisation
    ↓
Export
    ↓
Academic report
```

Derived information such as experiment rankings, accuracy differences, training/validation gaps and efficiency comparisons is calculated from persisted relational records.

This provides a clear distinction between stored facts and derived analysis.

---

## Session-Based Reporting

Reporting is Session-based.

A report does not require an individual Experiment to exist.

This is an intentional architectural distinction.

A report may be generated from a Session containing:

```
Session metadata;
dataset metadata;
environment information;
an Experiment Plan;
planned experiments;
completed experiments;
failed experiments;
incomplete experiments;
persisted results;
analytical summaries.
```

Conceptually:

```text
Session
   │
   ├── Session overview
   ├── Dataset context
   ├── Environment
   ├── Experiment Plan
   │
   └── Experiment Listing
          │
          ├── ANN Baseline
          ├── CNN Baseline
          ├── CNN GRU
          └── CNN LSTM
```

Reporting therefore supports both:

```
Session-level report
```

and:

```
Experiment-level report
```

An experiment-level report is a detailed view of one experiment. It is not the root reporting concept.

---

## Experiment Listing

The reporting system must support an experiment listing independently of detailed experiment reports.

A listing can provide an overview of experiments within a Session, including information such as:

```
experiment name;
experiment identifier;
run number;
architecture;
execution status;
start time;
duration;
validation accuracy where available;
test accuracy where available;
other summary information.
```

This means a useful report can exist even when:

```
no experiments have yet been executed;
experiments have been planned but not completed;
only some experiments have completed;
some experiments have failed;
individual experiment reports have not been generated.
```

---

## Reporting and Analysis Responsibilities

Reporting and analysis are responsible for retrieving persisted information and deriving useful comparisons.

They may:

```
list experiments;
compare experiments;
rank experiments;
calculate accuracy differences;
calculate training/validation gaps;
compare training duration;
compare parameter configurations;
identify performance patterns;
provide Session-level summaries;
provide Experiment-level summaries.
```

They must not:

```
redefine experiments;
change experiment parameters;
silently introduce experimental decisions;
depend on transient notebook state;
depend on transient Keras History objects.
```

---

## Visualisation

The visualisation layer is responsible for presenting persisted information graphically.

It may produce:

```
training/validation accuracy plots;
training/validation loss plots;
experiment comparison charts;
performance metric charts;
other figures supporting interpretation.
```

Visualisation must not make experimental decisions.

---

## Export

The export layer produces report-ready artifacts from persisted information and analysis.

This can include:

```
figures;
tables;
CSV exports;
JSON or other machine-readable results;
analytical summaries.
```

Export must not make experimental decisions.

---

## Static LaTeX Report

The academic report is maintained as a static LaTeX document rather than being generated as one large dynamic Python document.

Python generates data-dependent artifacts such as:

```
Bokeh visualisations;
report tables;
analytical summaries;
machine-readable result exports where useful.
```

The static LaTeX document provides:

```
the academic narrative;
methodology;
literature;
citations;
critical analysis;
discussion;
conclusions;
limitations;
references;
appendices.
```

Conceptually:

```text
SQLite database
       ↓
Reporting / Analysis
       ↓
Figures / tables / analysis artifacts
       ↓
Static LaTeX report
```

This keeps experimental data management separate from academic writing.

---

## Test-Set Policy

The validation partition is used for model development and selection.

The test partition is retained as an independent evaluation set.

The test set should not be repeatedly consulted during model development because doing so would weaken the independence of the final performance estimate.

The final selected model is evaluated on the test partition as a separate final evaluation.

Validation and final test evaluation must remain distinguishable in the persisted experimental record and final reporting.

---

## Technology

The project uses Python and selected scientific, machine-learning and data-management libraries, including:

```
TensorFlow
NumPy
h5py
SQLAlchemy
SQLite
Bokeh
pytest
```

---

## Environment

The primary execution environment is the existing Docker-based JupyterLab environment configured for TensorFlow and GPU acceleration.

Current environment:

```
Python 3.10.12
TensorFlow 2.19.1
ROCm 7.2.3
AMD GPU acceleration
```

PyCharm is used as the development environment.

The existing Docker/TensorFlow/ROCm environment is treated as the working development environment and is not unnecessarily recreated or replaced.

Environment information is also persisted as part of the Session so that the README is not the sole source of execution-context information.

The experiment configuration and the execution environment are deliberately separate.

For example:

```text
Experiment Specification
    use_cudnn = false
```

describes the requested recurrent implementation.

The Session environment records the actual execution context, such as:

```text
GPU vendor/device
TensorFlow version
ROCm/CUDA environment
GPU availability
GPU usage
```

This permits the same model-construction code to be used across different supported GPU environments while retaining the configuration and environment as separate provenance information.

---

## Project Structure

```text
src/
└── svhn/              Application source code

tests/                 Unit tests

data/                  Local SVHN dataset
                       (not committed to Git)

docs/                  Project documentation

reports/               Generated reports and figures

scripts/               Executable Python entry points
```

---

## Software Design

The application is designed using object-oriented Python principles.

The project includes or will include:

```
classes for dataset handling and validation;
Session and environment abstractions;
Experiment Plan and Experiment Specification abstractions;
Experiment execution abstractions;
model abstractions;
inheritance where it provides a meaningful relationship between related components;
user-defined exceptions for application-specific errors;
standard Python exception handling;
unit tests for useful application components;
relational database persistence using SQLAlchemy and SQLite;
reporting and visualisation components separated from persistence.
```

The intended responsibility boundaries are:

```text
Data
    → load and validate source data

Session
    → establish experimental provenance
    → capture execution environment
    → associate dataset context

Experiment Plan
    → define what the investigation intends to test

Experiment Specification
    → define the parameters and treatment of each experiment

Models
    → construct the requested neural-network architecture
    → consume YAML-defined architecture parameters

Experiments / Training
    → execute model runs
    → record execution information

Evaluation
    → calculate evaluation metrics

Database
    → persist structured experimental information

Results
    → provide application-level representations of persisted results

Reporting / Analysis
    → list, compare and analyse persisted results

Visualisation
    → construct figures

Export
    → produce report artifacts

Static LaTeX report
    → provide the academic narrative and critical discussion
```

---

## Reproducibility

Experiments use explicit configuration for relevant parameters such as:

```
random seeds;
dataset identity;
preprocessing;
model architecture;
layer configuration;
recurrent configuration;
recurrent units;
return_sequences;
use_cudnn;
optimiser;
learning rate;
batch size;
number of epochs;
regularisation.
```

Session metadata records the execution environment.

Experiment Specifications record the intended experimental treatment.

Experiments record actual execution.

Results record measured outcomes.

Together these provide a reproducible provenance chain:

```text
What?
  ↓
Experiment Specification

How?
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

## Version Control

Git is used for version control.

The project follows a development workflow involving:

```
develop as the integration branch;
feature branches for individual changes;
commits documenting development;
pushing feature branches to the remote repository;
pull requests for review;
merging reviewed changes into develop.
```

---

## Development Approach

The project deliberately avoids repeated small changes between interdependent modules.

For significant functionality, the development process is:

```text
Requirements
     ↓
Architecture
     ↓
Data ownership
     ↓
Module responsibilities
     ↓
Tests
     ↓
Implementation
     ↓
Full relevant test suite
     ↓
Module freeze
```

The architecture is implemented as a coherent foundation before downstream reporting, visualisation and export are completed.

A working implementation is not changed merely to satisfy an individual test if doing so would weaken the final architecture.

The current source tree, tests, documentation and experimental evidence define the authoritative implementation.

---

## Architectural Summary

The project is based on a Session-centred provenance model:

```text
                         SESSION
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
     Environment      Dataset Metadata   Experiment Plan
          │                 │                 │
          └─────────────────┴─────────────────┘
                            │
                   Experiment Specification
                            │
                       Experiment
                       /        \
                      /          \
             Epoch Results   Evaluation Results
                      \          /
                       \        /
                        Analysis
                            │
                       Reporting
                            │
                     Visualisation
                            │
                          Export
                            │
                    Static LaTeX Report
```

The architecture is designed around the principle that the system must preserve:

```
what was tested;
how it was tested;
with what it was tested;
using what parameters;
in what environment.
```

The Session provides the common provenance context.

The Experiment Plan defines what the investigation intends to test.

The Experiment Specification defines what a particular experiment will test and the parameters it will use.

YAML provides the explicit external configuration for those specifications.

The model layer constructs the requested architecture from that configuration.

The Experiment records what actually ran.

The Results record what happened.

Reporting and Analysis determine what the persisted evidence shows.

A report is not synonymous with an Experiment. Reporting is Session-based and can produce an overview or experiment listing even when no individual Experiment report exists.

This architecture is the foundation for the implementation and subsequent academic analysis.
