# MLOps Platform Architecture: Scalable Model Training & Inference on Databricks

> **Design for**: 10,000 models · 750M-record inference per model · < 24-hour SLA  
> **Platform**: Databricks Lakehouse · Unity Catalog · Delta Lake · MLflow  
> **Author**: System Design Case Study

---

## Executive Summary

This document presents an end-to-end MLOps platform architecture built on the **Databricks Lakehouse Platform** to train 10,000 machine learning models and run batch inference across 7.5 trillion total record-model predictions within a 24-hour window. The design leverages Delta Lake for ACID-compliant data storage, Unity Catalog for governance, MLflow for experiment tracking and model registry, and Databricks Workflows for orchestration — delivering a unified, cost-efficient, and auditable ML lifecycle.

### Key Design Principles

| Principle | Implementation |
|---|---|
| **Unified Platform** | Single Databricks workspace eliminates tool sprawl and data movement |
| **Medallion Architecture** | Bronze → Silver → Gold data layers for progressive refinement |
| **Feature Reuse** | Databricks Feature Store (Unity Catalog) for train-serve consistency |
| **Elastic Compute** | Auto-scaling clusters with spot instances for cost optimization |
| **Zero-Copy Governance** | Unity Catalog for lineage, access control, and audit without data duplication |
| **Reproducibility** | Delta Lake time travel + MLflow experiment tracking for full provenance |

### Scale Requirements Summary

| Metric | Value | Implication |
|---|---|---|
| Models | 10,000 | Parameterized training with parallel job orchestration |
| Training records/model | < 10M | Moderate per-model; massive in aggregate |
| Raw features | 3,000+ | Requires scalable feature engineering |
| Transformed features | 25,000–30,000 | Feature selection critical for inference speed |
| Inference records/model | 750M | PySpark distributed scoring |
| Total inference predictions | **7.5 trillion** | ~86.8M predictions/second sustained throughput |
| Inference SLA | < 24 hours | Requires ~4,000–6,000 cores sustained |

---

## 1. Architecture & Components

### High-Level Architecture

```mermaid
flowchart TB
    subgraph Sources["Data Sources"]
        S1["Transactional DBs"]
        S2["Event Streams<br/>(Kafka/Kinesis)"]
        S3["External APIs<br/>& Flat Files"]
    end

    subgraph Ingestion["1. Data Ingestion Layer"]
        AI["Auto Loader<br/>(Structured Streaming)"]
        DLT["Delta Live Tables<br/>(DLT Pipelines)"]
    end

    subgraph Lakehouse["2. Databricks Lakehouse (Delta Lake)"]
        Bronze["Bronze Layer<br/>Raw Data (Append-Only)"]
        Silver["Silver Layer<br/>Cleaned & Conformed"]
        Gold["Gold Layer<br/>Business-Level Aggregates"]
    end

    subgraph Features["3. Feature Engineering"]
        FP["Feature Pipelines<br/>(PySpark / Pandas UDFs)"]
        FS["Feature Store<br/>(Unity Catalog)"]
        FV["Feature Validation<br/>(Great Expectations)"]
    end

    subgraph Training["4. Model Training"]
        HPO["Hyperopt / Optuna<br/>Hyperparameter Tuning"]
        TF["Training Framework<br/>(XGBoost / LightGBM / sklearn)"]
        MLF["MLflow Tracking<br/>& Model Registry"]
    end

    subgraph Inference["5. Batch Inference"]
        IE["Inference Engine<br/>(Spark UDFs / mlflow.pyfunc)"]
        RP["Result Partitioning<br/>& Materialization"]
    end

    subgraph Governance["6. Governance & Monitoring"]
        UC["Unity Catalog<br/>(Lineage, ACLs, Audit)"]
        LM["Lakehouse Monitoring<br/>(Drift Detection)"]
        AL["Alerting<br/>(PagerDuty / Slack)"]
    end

    subgraph Orchestration["7. Orchestration"]
        DW["Databricks Workflows<br/>(Multi-Task Jobs)"]
        CI["CI/CD<br/>(GitHub Actions + Databricks Asset Bundles)"]
    end

    Sources --> Ingestion
    Ingestion --> Bronze
    Bronze --> DLT
    DLT --> Silver
    Silver --> DLT
    DLT --> Gold
    Gold --> FP
    FP --> FS
    FP --> FV
    FS --> TF
    TF --> HPO
    TF --> MLF
    MLF --> IE
    FS --> IE
    IE --> RP
    RP --> Gold

    UC -.-> Lakehouse
    UC -.-> Features
    UC -.-> Training
    UC -.-> Inference
    LM -.-> Inference
    LM -.-> AL

    DW --> Ingestion
    DW --> Features
    DW --> Training
    DW --> Inference
    CI --> DW
```

---

### 1a. Data Ingestion & Feature Engineering

#### Data Ingestion Pipeline

**Raw data processing** uses the Databricks **Medallion Architecture** (Bronze → Silver → Gold):

```mermaid
flowchart LR
    subgraph Bronze["Bronze (Raw)"]
        direction TB
        B1["Schema-on-read"]
        B2["Append-only ingestion"]
        B3["Full audit trail"]
    end

    subgraph Silver["Silver (Cleaned)"]
        direction TB
        S1["Schema enforcement"]
        S2["Deduplication"]
        S3["Type casting & nulls"]
        S4["Referential integrity"]
    end

    subgraph Gold["Gold (Business)"]
        direction TB
        G1["Aggregated features"]
        G2["Join-enriched tables"]
        G3["Business metrics"]
    end

    Bronze -->|"Delta Live Tables<br/>Expectations & Quality Rules"| Silver
    Silver -->|"Transformation<br/>& Aggregation"| Gold
```

| Layer | Purpose | Format | Retention |
|---|---|---|---|
| **Bronze** | Raw ingestion, schema-on-read, full audit trail | Delta Lake (append-only) | 90 days + archive to cold storage |
| **Silver** | Cleaned, deduplicated, conformed, type-enforced | Delta Lake (merge/upsert) | 1 year |
| **Gold** | Business-level aggregates, feature-ready tables | Delta Lake (overwrite partitions) | Current + 3 versions (time travel) |

**Ingestion Mechanisms:**

- **Auto Loader** (Structured Streaming): For cloud storage file arrival (CSV, JSON, Parquet). Handles schema evolution, exactly-once semantics, and file notification mode for cost efficiency.
- **Delta Live Tables (DLT)**: Declarative ETL pipelines with built-in data quality expectations. Each transformation step declares quality constraints (`EXPECT`, `EXPECT OR DROP`, `EXPECT OR FAIL`).
- **JDBC/Spark Connectors**: For relational database CDC via Debezium → Kafka → Auto Loader, or direct JDBC pulls for smaller sources.

#### Feature Engineering

**The Feature Challenge**: 3,000+ raw features transforming into 25,000–30,000+ engineered features requires careful architecture to avoid:
- Training-serving skew (different transform logic at train vs. inference)
- Computational explosion at inference time (30K features × 750M records)
- Memory pressure from wide DataFrames

**Feature Engineering Pipeline Architecture:**

```mermaid
flowchart TB
    subgraph Raw["Raw Feature Space (3,000+)"]
        R1["Numeric Features"]
        R2["Categorical Features"]
        R3["Temporal Features"]
        R4["Text Features"]
    end

    subgraph Transform["Transformation Layer (PySpark)"]
        T1["Numeric: Scaling, Binning,<br/>Polynomial Interactions"]
        T2["Categorical: Target Encoding,<br/>WoE, One-Hot (sparse)"]
        T3["Temporal: Lag, Rolling Window,<br/>Cyclical Encoding"]
        T4["Text: TF-IDF, Hashing,<br/>Embeddings"]
    end

    subgraph Selection["Feature Selection (25K→1K-3K)"]
        FS1["Variance Threshold Filter"]
        FS2["Mutual Information / IV"]
        FS3["Boruta / SHAP-based<br/>Feature Importance"]
        FS4["Correlation Pruning<br/>(|r| > 0.95 removal)"]
    end

    subgraph Store["Feature Store (Unity Catalog)"]
        ST1["Feature Tables<br/>(Delta Lake)"]
        ST2["Point-in-Time Lookups"]
        ST3["Online Store<br/>(DynamoDB/Cosmos)"]
    end

    Raw --> Transform
    Transform --> Selection
    Selection --> Store
```

**Key Design Decisions:**

1. **Feature Transformation as Spark Pipelines**: All feature transforms are implemented as PySpark `Transformer` classes within `spark.ml.Pipeline`. This ensures the same transformation logic is applied at training and inference — eliminating training-serving skew.

2. **Two-Phase Feature Strategy**:
   - **Phase 1 — Broad Transformation**: Generate all 25K–30K features using PySpark on Silver/Gold data. Store the full feature set in Delta Lake.
   - **Phase 2 — Model-Specific Selection**: Each model config specifies its feature subset (1,000–3,000 features selected via importance ranking). At inference time, only the selected features are computed, dramatically reducing cost.

3. **Feature Store (Databricks/Unity Catalog Feature Store)**:
   - Features are registered as **Feature Tables** in Unity Catalog
   - **Point-in-time correct** lookups prevent data leakage during training
   - **Online serving** via synced online tables (DynamoDB/Cosmos DB) for future real-time needs
   - Feature lineage tracked automatically via Unity Catalog

4. **Sparse Representation**: Categorical one-hot expansions stored as SparseVectors in Spark to reduce memory by 10–50× for high-cardinality features.

5. **Incremental Feature Computation**: Use Delta Lake's `MERGE` and change data feed (CDF) to only recompute features for new/changed records rather than full reprocessing.

**Handling 30K Features at Inference Scale:**

| Strategy | Impact | Implementation |
|---|---|---|
| Model-specific feature subsets | 10–15× fewer features computed | Feature selection stored per model in registry |
| Columnar pruning (Parquet/Delta) | Only read needed columns from disk | Spark column projection pushdown |
| Sparse encoding | 10–50× memory reduction | SparseVector for one-hot features |
| Partition pruning | Skip irrelevant data partitions | Delta Lake Z-order on key predicates |
| Cached feature tables | Avoid recomputation | Feature Store materialized views |

---

### 1b. Model Training Framework

#### Training Orchestration for 10,000 Models

```mermaid
flowchart TB
    subgraph Config["Model Configuration Registry"]
        MC["model_configs.yaml<br/>10,000 model definitions"]
        MP["Parameters per model:<br/>- model_id<br/>- model_type (xgb/lgbm/sklearn)<br/>- feature_set_id<br/>- hyperparameter_space<br/>- training_data_filter<br/>- target_column"]
    end

    subgraph Orchestration["Databricks Workflows"]
        MW["Meta-Workflow<br/>(Fan-Out Controller)"]
        B1["Batch 1<br/>Models 1–500"]
        B2["Batch 2<br/>Models 501–1000"]
        BN["Batch N<br/>Models 9501–10000"]
    end

    subgraph Cluster["Per-Batch Job Cluster"]
        direction TB
        TP["Task Parallelism<br/>(Spark Task Scheduling)"]
        TR1["Train Model A"]
        TR2["Train Model B"]
        TR3["Train Model C"]
        TRN["Train Model N"]
    end

    subgraph Tracking["MLflow"]
        EX["Experiment Tracking<br/>(Params, Metrics, Artifacts)"]
        MR["Model Registry<br/>(Staging → Production)"]
        LN["Model Lineage<br/>(Data → Features → Model)"]
    end

    Config --> Orchestration
    MW --> B1
    MW --> B2
    MW --> BN
    B1 --> Cluster
    B2 --> Cluster
    BN --> Cluster
    TP --> TR1
    TP --> TR2
    TP --> TR3
    TP --> TRN
    TR1 --> Tracking
    TR2 --> Tracking
    TR3 --> Tracking
    TRN --> Tracking
```

**Orchestration Strategy — Two-Level Parallelism:**

1. **Level 1 — Job-Level Parallelism** (Databricks Workflows):
   - 10,000 models are divided into **20 batches of 500 models** each.
   - Each batch is a separate Databricks Job with its own auto-scaling cluster.
   - Batches run in parallel (up to the workspace's concurrent job limit, typically 64–1000 depending on tier).

2. **Level 2 — Task-Level Parallelism** (within each Job):
   - Each batch cluster has 20–50 worker nodes.
   - Models within a batch are distributed as Spark tasks using `spark.sparkContext.parallelize(model_configs).foreach(train_model)`.
   - Each task trains a single model on a single executor core.

**Why not one job per model?**
Running 10,000 individual Databricks Jobs creates excessive overhead (cluster startup, API rate limits, orchestration complexity). Batching to 500 models per job achieves 20 parallel clusters × 50 concurrent model tasks = 1,000 models training simultaneously, with cluster startup amortized.

**Training Framework Selection per Model Type:**

| Model Type | Framework | Reason |
|---|---|---|
| Classification (binary/multi) | **XGBoost** (xgboost.spark) | Best accuracy-speed tradeoff, native Spark integration |
| Regression | **LightGBM** (SynapseML) | Faster training on large feature sets, lower memory |
| Clustering/Segmentation | **scikit-learn** (per-partition) | KMeans/DBSCAN on <10M records fits single-node |
| Deep Learning (if needed) | **PyTorch** via TorchDistributor | Distributed training on GPU clusters |

**Hyperparameter Optimization:**
- **Hyperopt** (built into Databricks) with `SparkTrials` for distributed Bayesian optimization.
- Each model gets 10–30 trials with early stopping.
- Best params logged to MLflow automatically.

**Model Parameterization:**
Each model is defined by a config entry:

```yaml
models:
  - model_id: "segment_us_retail_clf_001"
    model_type: "xgboost_classifier"
    target_column: "conversion_flag"
    feature_set_id: "fs_us_retail_v3"
    training_filter: "geography = 'US' AND segment = 'retail'"
    hyperparameter_space:
      max_depth: [3, 5, 7, 9]
      learning_rate: [0.01, 0.05, 0.1]
      n_estimators: [100, 300, 500]
      subsample: [0.7, 0.8, 0.9]
    evaluation_metrics: ["auc", "f1", "precision", "recall"]
    retrain_schedule: "weekly"
    champion_threshold:
      auc_min: 0.75
```

---

### 1c. Batch Inference

#### Inference Scale Analysis

| Parameter | Value |
|---|---|
| Records per model | 750,000,000 |
| Total models | 10,000 |
| Total predictions | 7,500,000,000,000 (7.5 trillion) |
| SLA | < 24 hours |
| Required throughput | **~86.8 million predictions/second** |

#### Inference Architecture

```mermaid
flowchart TB
    subgraph Data["Inference Data"]
        ID["Universe Table<br/>750M records<br/>(Delta Lake, Z-ordered)"]
    end

    subgraph Features["Feature Computation"]
        FC["Feature Pipeline<br/>(model-specific subset)"]
        FS["Feature Store Lookup<br/>(pre-computed features)"]
    end

    subgraph ModelLoad["Model Loading"]
        MR["MLflow Model Registry<br/>(Production Stage)"]
        MC["Model Cache<br/>(Broadcast Variable)"]
    end

    subgraph InferenceEngine["Distributed Inference Engine"]
        direction TB
        P1["Partition 1<br/>(~5M records)"]
        P2["Partition 2<br/>(~5M records)"]
        P3["Partition 3<br/>(~5M records)"]
        PN["Partition N<br/>(~5M records)"]

        S1["Score Batch"]
        S2["Score Batch"]
        S3["Score Batch"]
        SN["Score Batch"]

        P1 --> S1
        P2 --> S2
        P3 --> S3
        PN --> SN
    end

    subgraph Output["Results"]
        RT["Results Table<br/>(Delta Lake)<br/>Partitioned by model_id"]
        QA["Quality Assurance<br/>Score Distribution Checks"]
    end

    Data --> Features
    Features --> FC
    Features --> FS
    FC --> InferenceEngine
    FS --> InferenceEngine
    MR --> MC
    MC --> InferenceEngine
    InferenceEngine --> RT
    RT --> QA
```

**Inference Strategy — "Model-Sharded, Data-Parallel":**

1. **Model Sharding**: 10,000 models are divided into batches (e.g., 20 batches × 500 models). Each batch gets its own Databricks Job Cluster.

2. **Data Parallelism** (within each model): The 750M-record universe is partitioned into ~150 partitions of ~5M records each. Each Spark executor scores a partition against the current model using `mlflow.pyfunc.spark_udf()`.

3. **Model Broadcasting**: Each model artifact (XGBoost/LightGBM) is typically 10–500MB. It is loaded once and broadcast to all executors via Spark's broadcast variable, avoiding repeated deserialization.

4. **Sequential Model Loop with Parallel Data Scoring**: Within each batch job, models are iterated sequentially (or in small sub-batches), but each model's 750M records are scored in parallel across the cluster. This avoids memory pressure from loading too many models simultaneously.

**Throughput Estimation:**

| Component | Estimate |
|---|---|
| XGBoost predict throughput (1K features, single core) | ~100,000–300,000 records/sec |
| Executor cores per cluster | 200 (e.g., 25 nodes × 8 cores) |
| Cluster throughput per model | ~20M–60M records/sec |
| Time per model (750M records) | ~12–37 seconds |
| 500 models per batch job | ~1.7–5.2 hours |
| 20 parallel batch jobs | **Total: ~1.7–5.2 hours** |

This provides a comfortable buffer under the 24-hour SLA with significant room for feature computation overhead.

**Cost Efficiency Strategies:**

| Strategy | Savings | Implementation |
|---|---|---|
| **Spot/Preemptible Instances** | 60–80% | Databricks spot fallback pools, checkpointed progress |
| **Right-sized clusters** | 20–30% | Instance type selection matching CPU-bound workload (compute-optimized) |
| **Delta Cache** | 30–50% I/O reduction | SSD caching of frequently read Delta tables |
| **Column Pruning** | 70–90% I/O reduction | Only read features needed per model |
| **Cluster Reuse** | Eliminate startup overhead | Instance pools with idle instances pre-warmed |
| **Z-Ordering** | 50–80% scan reduction | Co-locate data by common filter predicates |

**Fault Tolerance:**

- **Checkpointed progress**: Completed model results are written to Delta Lake immediately. If a job fails, only incomplete models are re-run.
- **Spot instance fallback**: Databricks automatically falls back to on-demand instances if spot capacity is lost.
- **Idempotent writes**: `MERGE INTO` or partition-overwrite semantics ensure re-runs don't produce duplicates.
- **Job retries**: Databricks Workflows configured with automatic retry (max 2 retries per task).

---

## 2. Technology Stack

### Complete Stack Overview

```mermaid
flowchart TB
    subgraph Platform["Databricks Lakehouse Platform"]
        subgraph Compute["Compute"]
            SC["Spark Clusters<br/>(Auto-scaling)"]
            GPU["GPU Clusters<br/>(Optional DL)"]
            SQL["Databricks SQL<br/>(Analytics)"]
        end

        subgraph Storage["Storage"]
            DL["Delta Lake<br/>(ACID Tables)"]
            UC_S["Unity Catalog<br/>(Metastore)"]
            VOL["Volumes<br/>(Unstructured Data)"]
        end

        subgraph MLOps["MLOps"]
            MLF["MLflow<br/>(Tracking + Registry)"]
            FS["Feature Store<br/>(Unity Catalog)"]
            LHM["Lakehouse Monitoring<br/>(Drift Detection)"]
        end

        subgraph Orchestration["Orchestration"]
            DW["Databricks Workflows<br/>(Jobs + Tasks)"]
            DAB["Databricks Asset Bundles<br/>(CI/CD)"]
        end

        subgraph Governance["Governance"]
            UC["Unity Catalog<br/>(ACLs, Lineage, Audit)"]
        end
    end

    subgraph External["External Services"]
        GH["GitHub / Azure DevOps<br/>(Source Control)"]
        TF["Terraform<br/>(Infrastructure as Code)"]
        PD["PagerDuty / Slack<br/>(Alerting)"]
        GF["Grafana<br/>(Dashboards)"]
    end

    Platform --> External
```

### Technology Justification Table

| Category | Choice | Why This Over Alternatives |
|---|---|---|
| **ML Frameworks** | **XGBoost** + **LightGBM** + **scikit-learn** | Gradient boosted trees dominate tabular data. XGBoost has native Spark integration (`xgboost.spark`). LightGBM via SynapseML for memory efficiency. Scikit-learn for clustering. PyTorch/TensorFlow overkill for structured/tabular data at this scale. |
| **Language** | **PySpark** (Python + Spark) | Python is the ML ecosystem lingua franca. PySpark handles distributed processing natively. Pandas UDFs bridge single-node ML with Spark distribution. Scala offers marginal performance gains but limits data scientist productivity. |
| **Feature Store** | **Databricks Feature Store (Unity Catalog)** | Native integration eliminates data movement. Point-in-time lookups prevent leakage. Online store sync for future real-time. Feast would require separate infrastructure and maintenance. |
| **Pipeline Orchestration** | **Databricks Workflows** | Native multi-task DAGs with dependency management, cluster policies, and retry logic. No separate Airflow cluster to manage. For complex multi-workspace orchestration, supplement with Airflow using `DatabricksSubmitRunOperator`. |
| **Storage** | **Delta Lake** (on S3/ADLS/GCS) | ACID transactions, time travel, Z-ordering, change data feed, schema evolution. Parquet is the underlying format but lacks transactions. Iceberg is an alternative but has less Databricks integration. |
| **Model Tracking** | **MLflow** (Databricks-managed) | Native to Databricks with zero setup. Experiment tracking, model registry with staging/production lifecycle, model serving. DVC is file-centric and lacks integrated serving. |
| **Monitoring** | **Databricks Lakehouse Monitoring** + **Evidently** | Lakehouse Monitoring provides built-in drift detection on Delta tables. Evidently for custom statistical tests and report generation. Prometheus/Grafana for infrastructure metrics. |
| **Infrastructure as Code** | **Terraform** (Databricks provider) | Mature Databricks Terraform provider for workspace, cluster, job, and Unity Catalog provisioning. Ansible is procedural and less suited for cloud infrastructure. |
| **CI/CD** | **Databricks Asset Bundles (DABs)** + **GitHub Actions** | DABs provide native Databricks project packaging and deployment. GitHub Actions for PR-triggered testing and promotion. |
| **Alerting** | **PagerDuty** + **Slack** | PagerDuty for on-call escalation of critical failures. Slack for informational alerts and team notifications. |

---

## 3. Performance & Bottlenecks

### Potential Bottlenecks & Mitigations

```mermaid
flowchart LR
    subgraph Bottlenecks["Performance Bottlenecks"]
        BN1["Feature Engineering<br/>Explosion (30K features)"]
        BN2["Model I/O<br/>(10K model loads)"]
        BN3["Data Shuffle<br/>(750M-row joins)"]
        BN4["Cluster Startup<br/>Latency"]
        BN5["API Rate Limits<br/>(MLflow, Jobs API)"]
        BN6["Storage I/O<br/>(Read 750M × 10K)"]
        BN7["Memory Pressure<br/>(Wide DataFrames)"]
    end

    subgraph Mitigations["Mitigation Strategies"]
        M1["Feature Selection<br/>(30K → 1-3K per model)"]
        M2["Model Broadcasting<br/>+ Caching"]
        M3["Pre-joined Feature<br/>Tables (Denormalized)"]
        M4["Instance Pools<br/>(Pre-warmed)"]
        M5["Batch API Calls<br/>+ Async Operations"]
        M6["Delta Cache +<br/>Z-Ordering + Partition Pruning"]
        M7["Sparse Vectors +<br/>Column Pruning"]
    end

    BN1 --> M1
    BN2 --> M2
    BN3 --> M3
    BN4 --> M4
    BN5 --> M5
    BN6 --> M6
    BN7 --> M7
```

#### Detailed Bottleneck Analysis

| # | Bottleneck | Severity | Root Cause | Mitigation | Residual Risk |
|---|---|---|---|---|---|
| 1 | **Feature Explosion** | 🔴 Critical | 3K raw → 30K transformed features per record. At 750M records, this is a 22.5 trillion cell DataFrame. | Model-specific feature subsets (1–3K features). Lazy feature computation — only compute features a model actually uses. Sparse encoding for categoricals. | Feature selection must be robust; poor selection degrades model quality. |
| 2 | **Model Load Overhead** | 🟡 Medium | Loading 10,000 XGBoost models from MLflow registry involves deserialization + network I/O. | Broadcast models to executors. Cache in instance pool memory. Batch sequential model loading within each job. | Model artifacts >500MB may strain broadcast. |
| 3 | **Data Shuffle on Joins** | 🔴 Critical | Joining feature tables with inference universe triggers Spark shuffle of 750M rows. | Pre-materialize denormalized feature tables. Use bucketed joins. Broadcast smaller dimension tables. | Denormalization increases storage cost. |
| 4 | **Cluster Cold Start** | 🟡 Medium | Databricks cluster startup takes 3–8 minutes. With 20 batch jobs, this adds 60–160 minutes overhead. | Databricks Instance Pools with minimum idle instances. Cluster reuse across tasks in a workflow. | Instance pool costs for idle nodes. |
| 5 | **MLflow/API Throttling** | 🟢 Low | 10,000 model registrations and metric logs can hit MLflow API rate limits. | Batch logging with `mlflow.log_batch()`. Async metric writing. Rate-limited retry wrapper. | None significant with batching. |
| 6 | **Storage Throughput** | 🟡 Medium | Reading 750M records × 30K features repeatedly is ~180TB of raw data I/O per model. | Delta Cache on SSDs. Z-order on model partition keys. Column pruning (only read needed features). Read once, score many strategy. | I/O still dominates wall-clock time for feature-heavy models. |
| 7 | **Memory Pressure** | 🔴 Critical | 750M rows × 3K features × 8 bytes ≈ 18TB in memory simultaneously. | Process in partitions (5M rows each). Use Spark's spill-to-disk. Select compute-optimized instances with high memory-to-core ratio. | Spill-to-disk adds latency. |

### Pros, Cons & Limitations

#### ✅ Advantages

| Advantage | Detail |
|---|---|
| **Unified Platform** | Databricks provides compute, storage, MLOps, governance, and orchestration in a single platform — reducing operational complexity by 60–70% vs. a custom stack. |
| **Delta Lake ACID** | Concurrent reads/writes, time travel for reproducibility, schema evolution for changing feature spaces. |
| **Native MLflow** | Zero-infrastructure experiment tracking and model registry with automatic lineage. |
| **Elastic Scaling** | Auto-scaling clusters with spot instances provide cost-efficient burst capacity for training and inference. |
| **Unity Catalog Governance** | Centralized ACLs, data lineage, and audit logs satisfy GDPR/CCPA/HIPAA requirements without additional tools. |
| **PySpark + Pandas UDFs** | Data scientists work in Python/Pandas; Spark handles distribution transparently. |

#### ❌ Disadvantages & Limitations

| Disadvantage | Detail | Mitigation |
|---|---|---|
| **Vendor Lock-In** | Deep dependency on Databricks-specific features (Unity Catalog, DLT, Workflows). | Use open-source formats (Delta Lake is OSS, MLflow is OSS). Abstract Databricks-specific APIs behind interfaces. |
| **Cost at Scale** | Databricks DBU pricing on top of cloud compute can be 2–3× raw instance cost. | Spot instances, cluster policies, auto-termination. Rigorous cost monitoring with Databricks account-level usage APIs. |
| **Limited Real-Time** | Databricks is optimized for batch/micro-batch, not sub-100ms real-time inference. | For future real-time needs, deploy critical models to a separate serving layer (Databricks Model Serving or KServe on K8s). |
| **Cluster Startup Latency** | 3–8 minute cold start impacts iterative development and can delay SLA-critical pipelines. | Instance pools, serverless SQL warehouses, preemptive cluster warming. |
| **Complexity at 10K Models** | Managing 10,000 model configurations, feature sets, and schedules requires robust tooling. | Configuration-driven architecture with YAML/JSON model configs stored in version control. |
| **Single Workspace Limits** | Concurrent job limits (default 64–1000) may constrain parallelism. | Multi-workspace federation or workspace tier upgrade. |

#### Proposed Next Steps to Prove Scale

| # | Validation Step | Purpose | Timeline |
|---|---|---|---|
| 1 | **Proof of Concept (10 models, 10M records)** | Validate end-to-end pipeline on small scale | 2 weeks |
| 2 | **Benchmarking (100 models, 100M records)** | Measure training throughput, inference speed, and cost | 2 weeks |
| 3 | **Stress Test (1,000 models, 750M records)** | Identify bottlenecks at 10% scale | 3 weeks |
| 4 | **Cost Model Validation** | Compare projected vs. actual Databricks DBU costs | Concurrent with #2–3 |
| 5 | **Governance Audit** | Verify Unity Catalog lineage, ACLs, and audit trail completeness | 1 week |
| 6 | **Full Scale Pilot (10,000 models)** | Production readiness validation | 4 weeks |

---

## 4. Scalability & Optimization

### Scaling Model Training to 10,000 Models

```mermaid
flowchart TB
    subgraph Strategy["Scaling Strategy: Hierarchical Fan-Out"]
        Controller["Meta-Controller<br/>(Databricks Workflow)"]

        subgraph Level1["Level 1: Job Parallelism (20 Jobs)"]
            J1["Job 1<br/>Models 1-500"]
            J2["Job 2<br/>Models 501-1000"]
            JN["Job 20<br/>Models 9501-10000"]
        end

        subgraph Level2["Level 2: Task Parallelism (per Job)"]
            T1["Executor 1<br/>Model 1"]
            T2["Executor 2<br/>Model 2"]
            TN["Executor N<br/>Model 500"]
        end

        subgraph Level3["Level 3: Data Parallelism (per Model)"]
            D1["Partition 1"]
            D2["Partition 2"]
            DN["Partition N"]
        end
    end

    Controller --> Level1
    J1 --> Level2
    J2 --> Level2
    JN --> Level2
    T1 --> Level3
```

**Training Scaling Details:**

| Scaling Level | Mechanism | Parallelism |
|---|---|---|
| **Job-Level** | Databricks Workflows with parallel tasks | 20 concurrent jobs |
| **Task-Level** | `spark.sparkContext.parallelize(configs).foreach(train)` | 25–50 models/job in parallel |
| **Data-Level** | Spark partitioning of training data | 10–100 partitions per model |
| **HPO-Level** | Hyperopt SparkTrials | 4–8 concurrent trials per model |

**Estimated Training Wall-Clock Time:**

| Component | Estimate |
|---|---|
| Cluster startup (with instance pools) | 2–3 minutes |
| Feature retrieval per model (from Feature Store) | 30–60 seconds |
| XGBoost training (10M rows, 2K features, 30 HPO trials) | 15–30 minutes |
| Model registration + validation | 1–2 minutes |
| **Total per model** | **~20–35 minutes** |
| **500 models per job (50 parallel)** | **~3.5–6 hours** |
| **20 parallel jobs** | **Total: ~3.5–6 hours** |

### Parallelizing Inference over 750M Records

**Strategy: "Read Once, Score Many" with Model Batching**

For models sharing the same feature set, the universe data is read once and scored by multiple models sequentially — amortizing the I/O cost:

```mermaid
flowchart LR
    subgraph Read["Read Phase (Once)"]
        D["750M Records<br/>Delta Lake"] --> C["Cache in<br/>Delta Cache / SSD"]
    end

    subgraph Score["Score Phase (Sequential Models)"]
        C --> M1["Model 1<br/>Score"]
        C --> M2["Model 2<br/>Score"]
        C --> M3["Model 3<br/>Score"]
        C --> MN["Model N<br/>Score"]
    end

    subgraph Write["Write Phase"]
        M1 --> R["Results<br/>Delta Lake"]
        M2 --> R
        M3 --> R
        MN --> R
    end
```

**Compute Cost Optimization:**

| Technique | Savings | How It Works |
|---|---|---|
| **Spot Instances** | 60–80% | Use AWS Spot / Azure Spot VMs with Databricks spot fallback. Training and inference are fault-tolerant by design (checkpoint + retry). |
| **Instance Pools** | Eliminate startup cost | Pre-warm pools with minimum idle instances during scheduled inference windows. |
| **Auto-Scaling** | 30–40% | Scale clusters down during feature retrieval (I/O-bound), up during scoring (CPU-bound). |
| **Cluster Policies** | Prevent overspend | Enforce max nodes, instance types, and auto-termination via Databricks cluster policies. |
| **Reserved Capacity** | 30–50% for baseline | Purchase reserved instances/savings plans for the steady-state baseline compute. Spot for burst. |
| **Photon Engine** | 2–3× speedup | Databricks Photon for vectorized Delta Lake reads and UDF execution (C++ engine). |

**Processing Framework Summary:**

| Task | Framework | Why |
|---|---|---|
| Feature Engineering | **PySpark** | Distributed transforms on 750M rows, Spark ML pipelines |
| Model Training | **XGBoost/LightGBM** (single-node per model) | <10M rows fits single executor; distributed HPO via Hyperopt |
| Batch Inference | **PySpark** + `mlflow.pyfunc.spark_udf` | Distribute prediction across 150 partitions of 5M records |
| Result Aggregation | **Databricks SQL** | SQL analytics on scored results for business reporting |

---

## 5. Governance & Compliance

### Reproducibility Architecture

```mermaid
flowchart TB
    subgraph Reproducibility["Full Reproducibility Chain"]
        DC["Data Commit<br/>(Delta Lake Version)"]
        FV["Feature Version<br/>(Feature Store Snapshot)"]
        CC["Code Commit<br/>(Git SHA)"]
        MC["Model Config<br/>(YAML Version)"]
        EXP["MLflow Experiment<br/>(Run ID)"]
        MA["Model Artifact<br/>(MLflow Model URI)"]
        IR["Inference Run<br/>(Job Run ID + Timestamp)"]
    end

    DC --> FV
    FV --> EXP
    CC --> EXP
    MC --> EXP
    EXP --> MA
    MA --> IR
```

**Reproducibility Guarantees:**

| Dimension | Mechanism |
|---|---|
| **Data Versioning** | Delta Lake time travel. Every training run logs the Delta table version (`deltaTable.history()`). Exact data can be reproduced via `spark.read.format("delta").option("versionAsOf", N)`. |
| **Feature Versioning** | Feature Store snapshots with timestamp-based point-in-time lookups. Feature table versions tracked in Unity Catalog. |
| **Code Versioning** | All pipeline code in Git (GitHub/Azure DevOps). MLflow logs the Git commit SHA with each experiment run. |
| **Model Versioning** | MLflow Model Registry with explicit lifecycle stages (None → Staging → Production → Archived). Each version immutable. |
| **Config Versioning** | Model configuration YAMLs stored in Git alongside pipeline code. Changes tracked via PR review. |
| **Environment Versioning** | Cluster configurations and library versions pinned in `cluster_spec.json` and `requirements.txt`, logged as MLflow artifacts. |

### Model Lineage Tracking

Unity Catalog provides **automatic column-level lineage** across the entire data pipeline:

```
Raw Table (Bronze) → Transform Query → Silver Table → Feature Pipeline → Feature Table
→ Training Script → MLflow Model → Inference Job → Results Table
```

Every query, notebook, and job that reads or writes a Unity Catalog table automatically records lineage — no manual instrumentation needed.

### Access Controls & Audit

| Control | Implementation |
|---|---|
| **Role-Based Access (RBAC)** | Unity Catalog grants at catalog/schema/table/function level. Roles: Data Engineer, Data Scientist, ML Engineer, Auditor (read-only). |
| **Row/Column Security** | Dynamic views with `current_user()` for PII masking. Column masks for sensitive features (SSN, email, etc.). |
| **Audit Logs** | Unity Catalog system tables (`system.access.audit`) capture every data access, permission change, and model deployment. Retained for 365 days. |
| **Metadata Tracking** | MLflow tags on every run: `team`, `owner`, `use_case`, `data_classification`, `approval_status`. |
| **Secrets Management** | Databricks Secrets (backed by cloud KMS) for API keys, connection strings, and credentials. Never hardcoded. |

### Feature Space Change Management

| Change Type | Process |
|---|---|
| **New Feature Addition** | Add to feature pipeline → register in Feature Store → run A/B test against existing models → promote if improvement ≥ threshold. |
| **Feature Retirement** | Mark as deprecated in Feature Store → set `end_date` → retrain all dependent models without the feature → archive feature after all models migrated. |
| **Feature Modification** | Create new version of feature table → run shadow scoring with old and new features → compare model performance → promote new version. |
| **Schema Evolution** | Delta Lake schema evolution (`mergeSchema=true`) for additive changes. Breaking changes require explicit migration script. |

### Compliance Framework

| Standard | Implementation |
|---|---|
| **GDPR** | Right to erasure: Delta Lake `DELETE` with vacuum. Data minimization: Feature Store only retains features with documented business purpose. Consent tracking: Bronze layer captures consent flags. |
| **CCPA** | Data access requests: Unity Catalog search by user ID across all tables. Opt-out: Inference exclusion lists maintained in Delta table, joined before scoring. |
| **HIPAA** | Encryption at rest (cloud KMS) and in transit (TLS 1.3). PHI stored in dedicated catalog with restricted access. Audit logs for all PHI access. BAA with Databricks and cloud provider. |
| **SOX** | Model approval workflows (MLflow Registry staging → production requires authorized promotion). Separation of duties: Data scientists cannot deploy to production without ML engineer review. |

---

## 6. Automation & CI/CD

### CI/CD Pipeline Architecture

```mermaid
flowchart LR
    subgraph Dev["Development"]
        NB["Databricks Notebooks<br/>or IDE (VSCode)"]
        PR["Pull Request<br/>(GitHub)"]
    end

    subgraph CI["Continuous Integration"]
        UT["Unit Tests<br/>(pytest)"]
        IT["Integration Tests<br/>(Small Cluster)"]
        LT["Lint + Type Check<br/>(ruff, mypy)"]
        CT["Champion Test<br/>(Model Quality Gate)"]
    end

    subgraph CD["Continuous Deployment"]
        DAB["Databricks Asset Bundles<br/>(databricks bundle deploy)"]
        STG["Deploy to Staging<br/>Workspace"]
        SHD["Shadow Scoring<br/>(Canary)"]
        PRD["Promote to Production<br/>Workspace"]
    end

    subgraph Retrain["Continuous Retraining"]
        SCH["Scheduled Trigger<br/>(Weekly/Monthly)"]
        DR["Data Drift Detected"]
        RT["Retraining Pipeline"]
        CMP["Champion/Challenger<br/>Comparison"]
        REG["MLflow Registry<br/>Promotion"]
    end

    NB --> PR
    PR --> CI
    UT --> IT
    IT --> LT
    LT --> CT
    CI --> CD
    DAB --> STG
    STG --> SHD
    SHD --> PRD

    SCH --> RT
    DR --> RT
    RT --> CMP
    CMP --> REG
    REG --> PRD
```

### Continuous Integration for Retraining

**Retraining Triggers:**

| Trigger | Condition | Response |
|---|---|---|
| **Scheduled** | Weekly/monthly cron via Databricks Workflows | Full retraining pipeline for all 10,000 models |
| **Data Drift** | Lakehouse Monitoring detects feature distribution shift > threshold | Targeted retraining of affected models |
| **Performance Degradation** | Business KPI (e.g., conversion rate) drops below threshold | Emergency retraining with expanded HPO |
| **New Data Source** | New feature or data source added | Retraining with updated feature set |

### Model Quality Gates (Champion/Challenger)

Before any model is promoted to production:

```python
# Champion/Challenger comparison logic
def promote_if_better(new_model, champion_model, test_data, metrics):
    new_scores = evaluate(new_model, test_data, metrics)
    champion_scores = evaluate(champion_model, test_data, metrics)
    
    # All metrics must meet minimum thresholds
    meets_minimum = all(
        new_scores[m] >= thresholds[m] for m in metrics
    )
    
    # New model must be >= champion on primary metric
    # AND not degrade any secondary metric by > 2%
    is_better = (
        new_scores['primary'] >= champion_scores['primary']
        and all(
            new_scores[m] >= champion_scores[m] * 0.98
            for m in metrics
        )
    )
    
    if meets_minimum and is_better:
        promote_to_production(new_model)
    else:
        archive_challenger(new_model)
```

### CI/CD Pipeline for Training and Inference

| Stage | Training Pipeline | Inference Pipeline |
|---|---|---|
| **Code Push** | Push to `feature/` branch | Push to `feature/` branch |
| **Unit Tests** | Test feature transforms, model wrappers | Test scoring functions, output schemas |
| **Integration Test** | Train 5 models on 10K rows in CI cluster | Score 10K rows with mock model |
| **Quality Gate** | Champion/Challenger on holdout set | Score distribution within ±5% of expected |
| **Staging Deploy** | `databricks bundle deploy -t staging` | `databricks bundle deploy -t staging` |
| **Shadow Run** | Train 100 models, compare to production | Score 1M rows, compare to production scores |
| **Production Deploy** | `databricks bundle deploy -t prod` | `databricks bundle deploy -t prod` |
| **Post-Deploy Monitor** | Verify MLflow metrics populated | Verify results table populated + drift check |

### Handling Model Ensembles & Dependencies

```mermaid
flowchart TB
    subgraph DAG["Model Dependency DAG"]
        M_SEG["Segmentation Model<br/>(Clustering)"]
        M_PROP["Propensity Model<br/>(Classification)"]
        M_LTV["LTV Model<br/>(Regression)"]
        M_RISK["Risk Model<br/>(Classification)"]
        M_FINAL["Ensemble: Final Score<br/>(Weighted Average)"]
    end

    M_SEG -->|"segment_id<br/>as feature"| M_PROP
    M_SEG -->|"segment_id<br/>as feature"| M_LTV
    M_SEG -->|"segment_id<br/>as feature"| M_RISK
    M_PROP --> M_FINAL
    M_LTV --> M_FINAL
    M_RISK --> M_FINAL
```

**Dependency Resolution:**

- Model dependencies are declared in `model_configs.yaml` as `depends_on: [model_id_1, model_id_2]`.
- The orchestration controller builds a DAG and executes models in topological order.
- Databricks Workflows natively support task dependencies — dependent tasks wait until upstream tasks complete.
- Intermediate inference outputs are materialized to Delta Lake and consumed as features by downstream models.

### Data Scientist Custom Model Deployment

A data scientist deploys a custom model by:

1. **Develop** in a Databricks notebook or IDE with MLflow tracking enabled.
2. **Register** the model to MLflow Model Registry with a `pyfunc` or framework-native flavor.
3. **Create** a model config YAML entry specifying the model's feature set, target, and parameters.
4. **Submit PR** with the config change to the Git repository.
5. **CI/CD** automatically runs unit tests, integration tests, champion/challenger comparison.
6. **Review** by an ML engineer who approves the PR.
7. **Deploy** via `databricks bundle deploy` — the model is automatically included in the next training/inference cycle.

No custom infrastructure knowledge required. The platform abstracts cluster management, scheduling, and monitoring.

---

## 7. Monitoring & Observability

### Monitoring Architecture

```mermaid
flowchart TB
    subgraph DataSources["Monitoring Data Sources"]
        DS1["Model Predictions<br/>(Delta Lake)"]
        DS2["Feature Distributions<br/>(Feature Store)"]
        DS3["Ground Truth<br/>(Delayed Labels)"]
        DS4["Cluster Metrics<br/>(Ganglia / CloudWatch)"]
        DS5["Job Metrics<br/>(Workflows API)"]
    end

    subgraph Detection["Drift Detection Layer"]
        DD1["Databricks Lakehouse<br/>Monitoring"]
        DD2["Evidently AI<br/>(Custom Tests)"]
        DD3["Statistical Tests<br/>(KS, PSI, Chi²)"]
    end

    subgraph Alerting["Alerting"]
        AL1["Databricks SQL Alerts"]
        AL2["PagerDuty<br/>(P1/P2 Incidents)"]
        AL3["Slack<br/>(Informational)"]
        AL4["Email Digest<br/>(Daily Summary)"]
    end

    subgraph Dashboards["Dashboards"]
        GF1["Databricks SQL<br/>Dashboards"]
        GF2["Grafana<br/>(Infrastructure)"]
        GF3["Business KPI<br/>Dashboard"]
    end

    DataSources --> Detection
    Detection --> Alerting
    Detection --> Dashboards
```

### Model Drift & Data Drift at Scale

| Drift Type | Detection Method | Tool | Frequency |
|---|---|---|---|
| **Data Drift** (feature distribution shift) | Population Stability Index (PSI) per feature | Lakehouse Monitoring | Daily |
| **Concept Drift** (target distribution shift) | KS test on prediction distribution; AUC on labeled holdout | Evidently + MLflow | Weekly (or when labels arrive) |
| **Prediction Drift** (output distribution shift) | Wasserstein distance on score distributions | Lakehouse Monitoring | Per inference run |
| **Feature Drift** (individual feature shifts) | Chi-squared test (categorical), KS test (numerical) | Evidently | Daily |
| **Data Quality Drift** | Null rate, cardinality, range violations | Delta Live Tables expectations | Per ingestion |

**Scalable Drift Detection for 10,000 Models:**

- Drift metrics are computed as a **Databricks SQL query** over the inference results Delta table, partitioned by `model_id`.
- A single SQL query computes PSI for all 10,000 models simultaneously using window functions:

```sql
-- PSI computation across all models in one pass
WITH baseline AS (
    SELECT model_id, feature_name, bucket, pct AS baseline_pct
    FROM model_baselines
),
current AS (
    SELECT model_id, feature_name, bucket,
           COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY model_id, feature_name) AS current_pct
    FROM inference_results
    WHERE run_date = current_date()
    GROUP BY model_id, feature_name, bucket
)
SELECT
    b.model_id,
    b.feature_name,
    SUM((c.current_pct - b.baseline_pct) * LN(c.current_pct / b.baseline_pct)) AS psi
FROM baseline b
JOIN current c USING (model_id, feature_name, bucket)
GROUP BY b.model_id, b.feature_name
HAVING psi > 0.2  -- Alert threshold
```

### Alerting Integration

| Severity | Condition | Channel | Response |
|---|---|---|---|
| **P1 (Critical)** | Inference job failure, >50% models with PSI > 0.5 | PagerDuty → On-call ML Engineer | Immediate investigation, potential rollback |
| **P2 (High)** | >10% models with PSI > 0.25, AUC drop > 5% | PagerDuty + Slack | Next business day investigation, schedule retraining |
| **P3 (Medium)** | Individual model PSI > 0.2, feature quality degradation | Slack #ml-alerts channel | Weekly review, add to retraining queue |
| **P4 (Info)** | Job completion, training metrics summary, cost report | Email digest + Slack | No action required |

### Performance Logging & Telemetry

| Metric | Source | Storage | Retention |
|---|---|---|---|
| Training time per model | MLflow run metrics | MLflow tracking server | Indefinite |
| Inference throughput (records/sec) | Custom Spark accumulator | Delta Lake metrics table | 90 days |
| Cluster utilization (CPU, memory, I/O) | Databricks Ganglia metrics | Cloud monitoring (CloudWatch/Azure Monitor) | 30 days |
| Job success/failure rate | Databricks Workflows API | Delta Lake job metrics table | 1 year |
| Cost per model (DBUs) | Databricks Usage APIs | Delta Lake cost table | 1 year |

### Business Stakeholder Observability

For non-technical stakeholders, a **Databricks SQL Dashboard** provides:

| Dashboard Panel | Metric | Update Frequency |
|---|---|---|
| **Model Health Overview** | % models in green/yellow/red status | Daily |
| **Prediction Volume** | Total records scored, by model and segment | Per inference run |
| **Business KPI Tracker** | Conversion rate, revenue impact, LTV accuracy | Weekly |
| **Cost Dashboard** | DBU spend by pipeline stage, cost per model, month-over-month trend | Daily |
| **Data Freshness** | Time since last data ingestion, feature update, and inference run | Real-time |
| **Compliance Status** | Models with current approvals, audit finding status | Weekly |

---

## 8. Optional Discussion: Real-Time Capabilities

### Adaptation Path

```mermaid
flowchart LR
    subgraph Current["Current: Batch"]
        B1["Daily Batch<br/>Training"]
        B2["Daily Batch<br/>Inference"]
    end

    subgraph Phase1["Phase 1: Micro-Batch"]
        MB1["Hourly Incremental<br/>Training"]
        MB2["Hourly Incremental<br/>Inference"]
    end

    subgraph Phase2["Phase 2: Near Real-Time"]
        NRT1["Streaming Feature<br/>Updates"]
        NRT2["Databricks Model<br/>Serving (REST)"]
    end

    subgraph Phase3["Phase 3: Full Real-Time"]
        RT1["Online Learning<br/>(River/Vowpal Wabbit)"]
        RT2["Sub-100ms Inference<br/>(KServe on K8s)"]
        RT3["Kafka Streams<br/>Integration"]
    end

    Current --> Phase1
    Phase1 --> Phase2
    Phase2 --> Phase3
```

### Online Learning & Incremental Updates

| Approach | Implementation | Use Case |
|---|---|---|
| **Warm-Start Retraining** | Load existing XGBoost model weights, continue training on new data batch | Weekly/daily model refresh with minimal compute |
| **Online Learning** | Deploy River or Vowpal Wabbit models for incremental updates | High-velocity features (click-stream, real-time events) |
| **Continual Learning Pipeline** | Structured Streaming + Feature Store online tables + model update trigger | Models that need to adapt within hours of new data |

### Low-Latency Real-Time Inference

For key models requiring <100ms latency:

| Component | Technology | Latency |
|---|---|---|
| **Model Serving** | Databricks Model Serving (Serverless) | 10–50ms (p99) |
| **Feature Lookup** | Feature Store Online Tables (synced to DynamoDB/Cosmos DB) | 2–5ms |
| **Total End-to-End** | REST API call → Feature Lookup → Predict → Return | 20–80ms |
| **Scaling** | Serverless auto-scaling (0 to N instances) | Handles burst traffic |

For ultra-low-latency (<10ms):
- Export models to **ONNX Runtime** for optimized inference
- Deploy on **KServe** (Kubernetes) with GPU-backed instances
- Use **Redis** for feature caching with sub-millisecond lookups

### Streaming Data Integration

| Component | Batch (Current) | Streaming (Future) |
|---|---|---|
| **Ingestion** | Auto Loader (file-based trigger) | Auto Loader (continuous mode) or Kafka Direct |
| **Feature Computation** | PySpark batch transforms | Structured Streaming with watermarks |
| **Feature Store** | Offline tables (Delta Lake) | Online tables (synced to low-latency store) |
| **Inference** | Batch scoring job | Structured Streaming + `mlflow.pyfunc` UDF |
| **Results** | Delta Lake (append) | Delta Lake (streaming append) + Kafka output |

The key architectural advantage is that **the same Spark code works for both batch and streaming** — only the read/write modes change. This makes the migration path low-risk.

---

## Appendix A: Cost Estimation

### Monthly Cost Model (AWS us-east-1, Production)

| Component | Specification | Monthly Cost (Est.) |
|---|---|---|
| **Training Compute** | 20 jobs × 25 nodes × i3.2xlarge × 6 hrs × 4 runs/month | ~$28,000 |
| **Inference Compute** | 20 jobs × 50 nodes × c5.4xlarge × 5 hrs × 30 runs/month | ~$180,000 |
| **Spot Discount (70%)** | Applied to inference compute | -$126,000 |
| **Databricks DBUs** | ~800,000 DBUs/month (Jobs Compute tier) | ~$120,000 |
| **Storage (Delta Lake on S3)** | ~500TB (features + results + history) | ~$11,500 |
| **Instance Pools (Idle)** | 50 idle instances × 24/7 | ~$15,000 |
| **Monitoring & Dashboards** | Databricks SQL Serverless + alerting | ~$5,000 |
| **Networking & Data Transfer** | Cross-AZ, S3 transfer | ~$3,000 |
| **Total Estimated Monthly** | | **~$236,500** |
| **Per Model Per Month** | 10,000 models | **~$23.65/model** |

> **Note:** Costs are rough estimates. Actual costs depend on instance type availability, spot pricing, data volumes, and Databricks tier/contract.

### Cost Optimization Levers

| Lever | Potential Savings | Effort |
|---|---|---|
| Spot instances for inference | $126,000/month | Low (built-in Databricks feature) |
| Reserved instances for baseline | $30,000–50,000/month | Medium (requires commitment) |
| Feature selection (reduce features per model) | $20,000–40,000/month (less compute) | Medium (model-specific tuning) |
| Photon engine for Delta reads | $15,000–25,000/month (faster = fewer DBUs) | Low (cluster config change) |
| Right-sizing cluster nodes | $10,000–20,000/month | Low (benchmarking) |

---

## Appendix B: Databricks Asset Bundles Project Structure

```
mlops-platform/
├── databricks.yml                    # Bundle configuration
├── resources/
│   ├── training_workflow.yml         # Training job definition
│   ├── inference_workflow.yml        # Inference job definition
│   ├── monitoring_workflow.yml       # Monitoring job definition
│   └── cluster_policies.yml          # Cluster policies
├── src/
│   ├── data_ingestion/
│   │   └── dlt_pipeline.py          # Delta Live Tables pipeline
│   ├── feature_engineering/
│   │   ├── feature_transforms.py    # PySpark transforms
│   │   └── feature_store_register.py
│   ├── training/
│   │   ├── train_model.py           # Model training entry point
│   │   └── champion_challenger.py   # Quality gate logic
│   ├── inference/
│   │   ├── batch_score.py           # Batch inference entry point
│   │   └── result_validation.py     # Output quality checks
│   └── monitoring/
│       ├── drift_detection.py       # Drift metric computation
│       └── alerting.py              # Alert routing logic
├── tests/
│   ├── unit/
│   └── integration/
├── infrastructure/
│   └── terraform/
│       ├── main.tf
│       ├── variables.tf
│       └── outputs.tf
└── configs/
    ├── model_configs.yaml            # 10,000 model definitions
    └── feature_sets.yaml             # Feature set definitions
```
