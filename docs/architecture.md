# Session, Experiment and Reporting Architecture

## Frozen Design Decisions

**Status:** Frozen
**Purpose:** Architectural reference and implementation constraint
**Priority:** This document takes precedence over subsequent incremental implementation changes until the defined work is completed.

---

## 1. Purpose

This document records the architectural decisions for the experimental, persistence and reporting infrastructure of the SVHN digit-recognition project.

Its purpose is to establish a stable definition of:

* what a session is;
* what dataset metadata is;
* what an experiment plan is;
* what an experiment specification is;
* what an experiment is;
* what results are;
* what analysis is;
* what a report is;
* what visualisation is;
* what export is;
* what the static academic report is.

The architecture is designed to ensure that experimental evidence remains understandable and traceable after execution has completed.

The system must be capable of answering the following questions for a reported result or analysis:

> **What was tested?**

> **How was it tested?**

> **With what was it tested?**

> **Using what parameters?**

> **In what environment?**

The answer to these questions must be preserved through the session-based experimental record.

These definitions are considered **frozen**.

---

## 2. Central Architectural Principle

The central principle of the architecture is:

> **A result is only meaningful when its experimental context is preserved.**

An accuracy value by itself is insufficient evidence.

For example:

```text
validation_accuracy = 0.91
```

does not establish what model produced the result, what dataset was used, what preprocessing was applied, which parameters were used, or in which execution environment the model was trained.

The meaningful experimental record is therefore:

```text
Session
   │
   ├── Environment
   │
   ├── Dataset Metadata
   │
   ├── Experiment Plan
   │      │
   │      └── Experiment Specifications
   │
   └── Experiments
          │
          ├── Execution Information
          ├── Epoch Results
          └── Evaluation Results
```

Reporting and analysis operate on the persisted Session and its associated experimental records.

---

## 3. Development Rule

The project must not return to a cycle of small, circular modifications between related modules.

The intended approach is:

```text
Frozen design
     ↓
Complete implementation plan
     ↓
Implement the defined foundation
     ↓
Test the complete foundation
     ↓
Freeze the completed foundation
     ↓
Proceed to downstream functionality
```

A file should be changed as part of a planned piece of functionality rather than repeatedly modified to accommodate discoveries caused by incomplete design.

---

## 4. Frozen Terminology

The following terms have specific meanings within this project.

These meanings should not be redefined during implementation.

### 4.1 Session

A Session represents the context of an experimental investigation.

The Session is the top-level unit of experimental provenance.

It identifies the data, environment and experimental context shared by the experiments belonging to that investigation.

A Session should record information including:

```
session identity;
creation/start time;
Python version;
TensorFlow version;
relevant package versions;
operating-system information;
project/application version;
random seed configuration;
GPU availability;
whether GPU acceleration was actually used;
GPU/device information where available;
dataset identity;
dataset version or identifying information;
dataset structure and relevant metadata;
shared preprocessing configuration where applicable.
```

Conceptually:

```text
Session
├── Environment
├── Dataset Metadata
├── Shared Context
└── Experiments
```

A result must be traceable to its Session.

### 4.2 Dataset Metadata

Dataset Metadata describes the dataset on which the Session's experiments are based.

Relevant information includes:

```
dataset name;
dataset file identity;
dataset path or source;
dataset format;
dataset version or equivalent identifying information;
file/hash/fingerprint information where appropriate;
training partition information;
validation partition information;
test partition information;
sample counts;
image dimensions;
image data type;
label data type;
validated image value range;
validated label range;
validation status;
validation timestamp;
other validated structural characteristics.
```

The dataset itself does not need to be duplicated into the relational database.

The database stores the metadata describing the dataset used by the Session.

The relationship is:

```text
Session
   ↓
Dataset Metadata
   ↓
Experiments
```

### 4.3 Experiment Plan

An Experiment Plan represents the collection of experiments that the investigation intends to perform.

The plan determines what will be tested.

Multiple experiments may use the same architecture while having different configurations.

For example:

```text
Session
   ↓
Experiment Plan
   ├── ANN Baseline
   ├── ANN with increased capacity
   ├── CNN Baseline
   ├── CNN with additional regularisation
   ├── CNN GRU
   ├── CNN GRU with different recurrent units
   ├── CNN LSTM
   └── CNN LSTM with different recurrent settings
```

Each planned experiment is represented by an Experiment Specification.

The experiment runner executes the specifications contained in the plan.

The system therefore has an explicit answer to:

> How does the system know what to test and which parameters to use?

The answer is:

> The Experiment Plan provides Experiment Specifications, and each specification explicitly defines the parameters for that experiment.

The system does not infer experimental configurations from other experiments or from trained models.

### 4.4 Experiment Specification

An Experiment Specification defines exactly what a particular experiment is intended to test.

It is the explicit configuration from which an experiment is constructed.

The system must not infer experimental parameters retrospectively from a trained model or its results.

The Experiment Specification is represented by the experiment configuration, normally supplied through YAML.

It may contain, as appropriate:

```
experiment name;
architecture;
model configuration;
layer configuration;
convolutional configuration;
recurrent model type;
recurrent unit count;
recurrent return_sequences setting;
recurrent cuDNN usage setting;
classifier configuration;
dropout;
regularisation;
preprocessing choices;
optimiser;
learning rate;
batch size;
number of epochs;
random seed where experiment-specific;
other parameters required by the selected architecture or experimental treatment.
```

The exact parameter set may differ between architecture families.

For example, recurrent parameters are relevant to CNN-GRU and CNN-LSTM experiments but not to conventional ANN or CNN experiments.

The specification therefore represents the intended experimental treatment rather than forcing every experiment to contain irrelevant parameters.

The Experiment Specification is the authoritative source for:

```
What was tested?
How was it configured?
Using what parameters?
```

### 4.5 YAML as Experiment Configuration

The YAML experiment definition is the external configuration source for the Experiment Plan.

Architecture parameters must not be unnecessarily hard-coded into the model factory when they represent experimental choices.

For example, a recurrent experiment may define:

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

A second CNN-GRU experiment may therefore use different parameters without requiring changes to Python source code:

```yaml
- name: "CNN GRU Larger"
  architecture: "CNN_GRU"

  convolution:
    filters: [32, 64]
    kernel_size: 3
    pooling: 2

  recurrent:
    type: "gru"
    units: 256
    return_sequences: false
    use_cudnn: false

  classifier:
    units: 128
    activation: "relu"
    dropout: 0.25

  optimizer: "Adam"
  learning_rate: 0.0005
  batch_size: 128
  epochs: 20
```

The model implementation reads these values and constructs the requested architecture.

The Python model factory therefore provides the mechanism for constructing models; the YAML experiment specification provides the experimental configuration.

### 4.6 Recurrent Configuration

For CNN-recurrent architectures, recurrent implementation choices that can affect the experiment must be configurable.

These include, where supported:

```
recurrent type;
recurrent units;
return_sequences;
use_cudnn;
recurrent dropout where applicable;
other relevant recurrent-layer parameters.
```

`return_sequences` determines whether the recurrent layer returns the complete sequence or only its final output.

For the current CNN-recurrent classifier architecture, the recurrent layer feeds a classifier, so the expected configuration is normally:

```yaml
return_sequences: false
```

`use_cudnn` is also an explicit experiment configuration.

This is important because the appropriate setting can depend on the TensorFlow/Keras execution environment and the intended implementation.

For example:

```yaml
use_cudnn: false
```

may be required for a configuration using a non-cuDNN recurrent implementation, while:

```yaml
use_cudnn: true
```

may be appropriate when deliberately using the supported cuDNN implementation on an NVIDIA environment.

The same Python model code can therefore be used across different GPU environments without changing the model source merely to switch this experimental setting.

The environment itself remains a Session-level provenance record.

### 4.7 Experiment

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

The Experiment therefore provides the link between:

```
the Session context;
the Experiment Specification;
the actual execution;
the resulting measurements.
```

An Experiment should record execution information such as:

```
execution identity;
run number where applicable;
start time;
completion time;
duration;
execution status;
relevant execution metadata;
the associated Experiment Specification;
the associated Session.
```

A persisted Experiment must remain understandable after the original in-memory Python objects no longer exist.

The Experiment is the authoritative record of:

```
What actually ran.
```

### 4.8 Environment

Environment information is part of the experimental context and must therefore be persisted.

The Session should record relevant execution environment information including:

```
Python version;
TensorFlow version;
NumPy version;
Pandas version;
SQLAlchemy version;
Bokeh version;
operating-system information;
GPU availability;
GPU usage;
GPU/device information;
project/application version;
random seed configuration.
```

The distinction between configuration and environment is important.

For example:

```text
Experiment Specification
    use_cudnn = false
```

records what the experiment requested.

The Session environment records:

```text
GPU available = true
GPU vendor/device = ...
TensorFlow version = ...
ROCm/CUDA environment = ...
```

This allows the persisted record to distinguish the intended model configuration from the hardware/software environment in which it actually executed.

### 4.9 Epoch Results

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

Epoch Results belong to the actual Experiment execution.

They are not part of the Experiment Specification because they are outcomes rather than inputs.

### 4.10 Evaluation Results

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

Evaluation Results are outcomes.

They must not be confused with the parameters that produced them.

The database should therefore preserve:

```text
Session
   ↓
Experiment Specification
   ↓
Experiment
   ↓
Evaluation Result
```

Validation and final test evaluation must remain distinguishable.

### 4.11 Analysis

Analysis is the interpretation and comparison of persisted experimental information.

Analysis may include:

```
experiment rankings;
accuracy differences;
validation performance comparisons;
training/validation gaps;
loss comparisons;
efficiency comparisons;
parameter comparisons;
architecture comparisons;
optimisation comparisons;
preprocessing comparisons;
identification of trends or patterns.
```

Analysis is derived from persisted records.

It must not redefine experiments or silently introduce experimental parameters.

### 4.12 Report

A Report is a structured presentation of persisted experimental information and/or analytical results.

A report does not require an individual Experiment to exist.

A report may be generated from:

```
a complete Session;
multiple Experiments within a Session;
a subset of Experiments;
persisted results;
analytical summaries;
dataset/session metadata;
experiment comparisons;
training histories.
```

Therefore:

```text
Persisted Session Data
        ↓
Reporting / Analysis
        ↓
Reports
```

The reporting system must not be designed exclusively around:

```text
Experiment → Report
```

The correct conceptual relationship is:

```text
Session
   ↓
Reporting / Analysis
   ↓
Session-level and Experiment-level reports
```

### 4.13 Visualisation

Visualisation is the graphical presentation of persisted information and analysis.

It is responsible for:

```
constructing Bokeh visualisations;
plotting training and validation history;
comparing experiments;
presenting performance metrics;
supporting interpretation.
```

Visualisation must not make experimental decisions.

### 4.14 Export

Export is responsible for producing report-ready artifacts from persisted information and analysis.

It may produce:

```
figures;
tables;
CSV files;
JSON or other machine-readable exports;
analytical summaries;
other report artifacts.
```

Export must not make experimental decisions.

### 4.15 Static LaTeX Report

The Static LaTeX Report is the manually maintained academic document.

It is responsible for:

```
academic argument;
methodology;
literature;
interpretation;
critical discussion;
conclusions;
limitations;
references;
appendices.
```

The academic report is not to be generated as one large dynamic Python string.

Python produces data-dependent artifacts that support the static LaTeX document.

---

## 5. Session as the Root Experimental Context

The relational design must treat the Session as the top-level experimental context.

The conceptual structure is:

```text
SESSION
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
      ├── Execution Information
      │
      ├── Epoch Results
      │
      └── Evaluation Results
```

Reporting operates at the Session level:

```text
SESSION
   │
   ├── persisted context
   ├── experiments
   └── results
          ↓
     Reporting / Analysis
          ↓
      Visualisation
          ↓
        Export
          ↓
   Static LaTeX Report
```

The Session is therefore the common provenance boundary.

A persisted result should be capable of being traced through:

```text
Evaluation Result
       ↓
Experiment
       ↓
Experiment Specification
       ↓
Experiment Plan
       ↓
Session
       ↓
Dataset Metadata
       ↓
Environment
```

---

## 6. The Five Required Experimental Questions

### 6.1 What was tested?

Answered by:

```text
Experiment Plan
       ↓
Experiment Specification
```

### 6.2 How was it tested?

Answered by:

```text
Experiment Specification
       +
training configuration
       +
evaluation procedure
       +
Experiment execution information
```

### 6.3 With what was it tested?

Answered by:

```text
Session
   ↓
Dataset Metadata
```

### 6.4 Using what parameters?

Answered primarily by the Experiment Specification.

Parameters must be explicit.

Examples include:

```text
architecture = CNN
filters = [32, 64]
kernel_size = 3
pooling = 2
dropout = 0.25
optimizer = Adam
learning_rate = 0.001
batch_size = 128
epochs = 20
```

For a recurrent experiment:

```text
architecture = CNN_RECURRENT
recurrent_type = GRU
recurrent_units = 128
return_sequences = false
use_cudnn = false
dropout = 0.25
```

### 6.5 In what environment?

Answered by:

```text
Session
   ↓
Environment Metadata
```

---

## 7. Explicit Experimental Parameters

The system must never rely on undocumented defaults to determine what an experiment tested.

Where a parameter is relevant to an experiment, its value must be represented by the Experiment Specification.

This applies to ANN, CNN and CNN-recurrent architectures.

For example:

```yaml
- name: "CNN Baseline"
  architecture: "CNN"

  layers:
    - type: "Conv2D"
      filters: 32
      kernel_size: 3
      activation: "relu"

    - type: "MaxPooling2D"
      pool_size: 2

  optimizer: "Adam"
  learning_rate: 0.001
  batch_size: 128
  epochs: 20
```

The same architecture may appear more than once in an Experiment Plan.

Each occurrence represents a separate Experiment Specification and can have its own configuration.

The architecture name identifies the model family; it does not uniquely identify an experiment.

For example:

```text
CNN
 ├── CNN Baseline
 ├── CNN Increased Capacity
 └── CNN Higher Dropout
```

are separate experiments despite sharing the same architecture family.

---

## 8. Separation of Responsibilities

### Data layer

Responsible for:

```
locating data;
loading data;
validating data;
exposing dataset metadata.
```

It does not perform experiment analysis.

### Session layer

Responsible for:

```
creating the experimental context;
capturing environment metadata;
associating the dataset context with the Session;
providing the common context for experiments.
```

### Experiment Plan layer

Responsible for:

```
defining the collection of experiments to be performed;
creating Experiment Specifications;
preserving the intended investigation structure.
```

### Experiment Specification layer

Responsible for:

```
defining what will be tested;
defining model and training parameters;
defining experiment-specific preprocessing;
validating experimental configuration.
```

### Model layer

Responsible for:

```
constructing the requested neural-network architecture;
translating Experiment Specification values into Keras model layers;
avoiding unnecessary hard-coded experimental parameters.
```

The model layer does not decide which architecture or parameter values should be tested.

For example, the model factory may construct:

```text
ANN
CNN
CNN + GRU
CNN + LSTM
```

but the Experiment Specification determines the particular layer sizes, recurrent settings, dropout values and other experimental parameters.

### Experiment layer

Responsible for:

```
executing a specified experiment;
recording execution information;
linking the Specification to the Session;
linking the execution to its results.
```

### Training layer

Responsible for:

```
performing model training;
producing training history;
returning training outcomes.
```

### Evaluation layer

Responsible for:

```
evaluating trained models;
calculating explicitly defined metrics;
distinguishing validation evaluation from final test evaluation.
```

### Database layer

Responsible for:

```
persisting Session information;
persisting Environment metadata;
persisting Dataset Metadata;
persisting Experiment Plans;
persisting Experiment Specifications;
persisting Experiments;
persisting Epoch Results;
persisting Evaluation Results.
```

The database is the persistent source of experimental records.

### Results layer

Responsible for:

```
converting persisted database records into application-level result representations;
providing structured data to reporting and analysis.
```

It must not become a second independent source of experimental truth.

### Reporting/Analysis layer

Responsible for:

```
retrieving persisted results;
generating Session-level reports;
generating Experiment-level reports where required;
listing experiments and their status;
comparing experiments;
calculating analytical summaries;
identifying patterns;
supporting critical interpretation.
```

Reporting must not redefine experiments.

A report may exist without an individual Experiment because reporting can operate on Session-level information and persisted collections of experiments.

### Visualisation layer

Responsible for:

```
presenting persisted data graphically;
constructing Bokeh visualisations;
supporting interpretation.
```

It must not make experimental decisions.

### Export layer

Responsible for:

```
exporting generated figures;
exporting tables;
exporting machine-readable analytical material where required.
```

It must not make experimental decisions.

### Static LaTeX report

Responsible for:

```
academic argument;
methodology;
literature;
interpretation;
critical discussion;
conclusions;
limitations;
references;
appendices.
```

---

## 9. Database Design Principle

The database must be relational rather than treating each Experiment as an isolated record.

The conceptual structure must preserve the dependencies between:

```text
Session
Dataset Metadata
Environment Metadata
Experiment Plan
Experiment Specification
Experiment
Epoch Results
Evaluation Results
```

The Session must remain the root provenance context.

The architecture must also preserve the distinction between:

```text
Architecture
```

and:

```text
Experiment Specification
```

An architecture may be reused by many experiments.

Each experiment retains its own explicit configuration.

---

## 10. Reporting Principle

Reporting must be based on persisted information.

The reporting layer must not depend upon:

```
transient Keras History objects;
notebook variables;
console output;
temporary in-memory experiment configuration.
```

The intended relationship is:

```text
Training / Execution
        ↓
Persisted Session + Experiment Records
        ↓
Reporting / Analysis
        ↓
Visualisation
        ↓
Export
        ↓
Academic Report
```

Reporting is Session-based.

This means that a report can describe:

```
the Session itself;
the dataset used;
the execution environment;
the experiment plan;
experiments that were executed;
experiments that are incomplete or failed;
persisted results;
comparisons between experiments;
derived analysis.
```

---

## 11. Experiment Listing

The reporting layer must support listing experiments independently of generating a detailed Experiment report.

An experiment listing may include:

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

Conceptually:

```text
Session Report
│
├── Session metadata
├── Dataset metadata
├── Environment
├── Experiment Plan
│
└── Experiment Listing
      ├── ANN Baseline
      ├── CNN Baseline
      ├── CNN GRU
      └── CNN LSTM
```

The listing provides a Session-level overview before detailed experiment analysis.

This also means a report can be generated when:

```
no experiments have yet been executed;
experiments have been planned but not completed;
some experiments have completed;
some experiments have failed;
only a subset of experiments has persisted results.
```

---

## 12. Test-Set Principle

The validation partition is used for model development and model selection.

The test partition remains an independent final evaluation set.

The workflow is:

```text
Experiment specifications
        ↓
Training
        ↓
Validation results
        ↓
Model comparison
        ↓
Final model selection
        ↓
Independent test evaluation
```

Test results must not be repeatedly used to guide model development.

The final test evaluation must be distinguishable from validation results in the persisted data and final report.

---

## 13. Reproducibility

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

Together these provide the required provenance chain:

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

Parameters?
  ↓
Experiment Specification

Environment?
  ↓
Session Environment

What happened?
  ↓
Epoch + Evaluation Results
```

---

## 14. Implementation Order

The implementation must follow the architectural dependency order:

```text
1. Freeze terminology and architecture
              ↓
2. Implement Session model/context
              ↓
3. Implement Environment metadata
              ↓
4. Implement Dataset Metadata relationship
              ↓
5. Implement Experiment Plan
              ↓
6. Implement Experiment Specification
              ↓
7. Implement Experiment relationship
              ↓
8. Implement Epoch Results
              ↓
9. Implement Evaluation Results
              ↓
10. Integrate YAML-driven model construction
              ↓
11. Integrate training execution
              ↓
12. Integrate evaluation
              ↓
13. Test the complete persistence/execution foundation
              ↓
14. Freeze the completed foundation
              ↓
15. Complete Session-based reporting/analysis
              ↓
16. Complete visualisation
              ↓
17. Complete export
              ↓
18. Complete static LaTeX report
```

---

## 15. Implementation Constraint

Before changing the existing implementation, perform one complete design pass against this document.

Identify:

```
existing functionality that remains valid;
existing functionality that must be replaced;
functionality that can be migrated;
functionality that is missing;
tests that must change;
tests that must be added;
files affected by the complete change.
```

Then implement the planned foundation as a coherent unit.

Do not repeatedly rediscover these requirements while implementing them.

---

## 16. Testing Constraint

Tests must reflect the frozen architecture.

Testing must establish at least:

### Session

```
Session creation;
environment metadata persistence;
GPU metadata persistence;
Session/dataset relationship;
Session identity and lifecycle information.
```

### Dataset Metadata

```
dataset identity persistence;
dataset source/path persistence;
dataset fingerprint/version persistence where available;
partition metadata persistence;
validation metadata persistence;
relationship to Session.
```

### Experiment Plan

```
plan creation;
specification collection;
preservation of planned experiments;
multiple specifications using the same architecture;
relationship to Session where applicable.
```

### Experiment Specification

```
required parameters;
configuration validation;
architecture-specific parameters;
preprocessing configuration;
recurrent parameters;
return_sequences configuration;
use_cudnn configuration;
persistence.
```

### Experiment

```
association with Session;
association with Specification;
execution metadata;
execution status;
persistence.
```

### Epoch Results

```
association with Experiment;
correct epoch ordering;
metric persistence;
timing persistence.
```

### Evaluation Results

```
association with Experiment;
validation metrics;
test metrics when performed;
classification metrics;
distinction between validation and final test evaluation.
```

### Reporting

```
Session-level report generation;
report generation when no experiments exist;
experiment listing;
report generation from persisted information;
comparison of multiple experiments;
reporting without reliance on transient Keras objects.
```

### End-to-End Relationship

The tests must demonstrate that a persisted result can be traced through:

```text
Evaluation Result
       ↓
Experiment
       ↓
Experiment Specification
       ↓
Experiment Plan
       ↓
Session
       ↓
Dataset Metadata
       ↓
Environment
```

This traceability is a core requirement of the architecture.

---

## 17. Frozen Boundary

The following definitions are now considered frozen:

```
Session = the top-level context of an experimental investigation.

Dataset Metadata = the persisted description and identity of the data on which that Session is based.

Environment = the persisted execution context in which the Session's experiments were performed.

Experiment Plan = the collection of experiments the investigation intends to perform.

Experiment Specification = the explicit definition of what a particular experiment will test and the parameters it will use.

YAML configuration = the external representation of the Experiment Plan and its Experiment Specifications.

Architecture = a reusable model family such as ANN, CNN, CNN-GRU or CNN-LSTM.

Experiment = the actual execution of an Experiment Specification within a Session.

Epoch Results = the recorded training history of an Experiment.

Evaluation Results = the measured performance produced by an Experiment.

Analysis = interpretation and comparison of persisted experimental information.

Reporting = production of Session-level and Experiment-level reports from persisted information and analysis.

Visualisation = graphical presentation of persisted information.

Export = production of report-ready artifacts from persisted information.

Static LaTeX Report = the manually maintained academic document containing the research narrative, evidence and critical discussion.
```

These definitions are sufficient for implementation.

---

## 18. Completion Rule

The work defined by this document must be completed before unrelated modifications are undertaken.

Completion means that:

```
the relational foundation exists;
Session metadata is persisted;
environment metadata is persisted;
Dataset Metadata is associated with the Session;
Experiment Plans exist;
Experiment Specifications explicitly define experimental parameters;
multiple experiments can use the same architecture with independent configurations;
YAML configuration is translated into model construction;
recurrent configuration is explicit;
Experiments are associated with their Specifications and Sessions;
execution information is persisted;
Epoch Results are persisted;
Evaluation Results are persisted;
the complete provenance relationship is tested;
the training layer uses the defined structures;
the evaluation layer uses the defined structures;
Session-based reporting can be generated;
experiment listings can be generated;
reporting can operate when no individual Experiment report exists;
the relevant test suite passes;
the implementation is documented sufficiently to establish the new architecture.
```

Only after this foundation has been completed and frozen should work continue on:

```
advanced reporting/analysis;
visualisation;
export;
static LaTeX report construction.
```

---

## 19. Final Architectural Principle

The architecture can be summarised as:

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

The database provides the persistent relational backbone connecting these components.

The Session defines the context in which the investigation takes place.

The Dataset Metadata defines with what the investigation was performed.

The Experiment Plan defines what the investigation intends to test.

The Experiment Specification defines what a particular experiment will test and using which parameters.

The YAML configuration provides the explicit external representation of those experiment specifications.

The architecture/model layer constructs the requested model but does not decide the experimental parameters.

The Experiment records what actually ran and how it was executed.

The results record what happened.

The Reporting/Analysis layer explains what the persisted evidence shows.

A report is therefore not synonymous with an Experiment.

The reporting system is Session-based and can provide a listing, overview, comparison or detailed analysis even when no individual Experiment report exists.

