# MLOps Platform Case Study — Interview Talking Points

**Core numbers to keep in your head:** 10,000 models · <10M training records/model · 3,000+ raw features → 25–30K engineered · 750M records scored per model · 7.5 trillion total inference computations/day.

**The one insight that should anchor everything you say:** the naive read of "7.5 trillion inferences" makes people panic about compute. The real lever is realizing **feature computation, not model scoring, is the dominant cost** — and it can be decoupled from the number of models. Lead with this in the interview; it signals systems thinking rather than just tool-listing.

---

## 1. Architecture & Components

**Feature engineering (the hardest part of this problem):**
- Compute the feature vector for each of the 750M records **once**, not once per model. That turns the cost model from *records × features × 10,000 models* into *records × features (once)* + *records × features_used_per_model (scoring only)*. Say this explicitly — it's the single biggest cost/complexity reduction in the whole design.
- Not every model needs all 25–30K features. Segment models likely draw from overlapping feature *families* (e.g. transaction-based, demographic, behavioral). Group features into reusable feature sets; each model declares which sets/subsets it consumes.
- Use a feature store (offline store in Parquet/Delta/Iceberg on S3, online store in Redis/DynamoDB if any low-latency need arises) to guarantee point-in-time correctness and prevent train/serve skew.
- PySpark (or Ray) for the distributed transform layer — this is a wide-table, high-cardinality tabular problem, not a deep learning problem, so Spark's columnar engine is a natural fit.

**Training orchestration for 10,000 models:**
- Each model is individually small (<10M rows), so the challenge is *fan-out orchestration*, not single-job distributed training. Use a DAG orchestrator (Kubeflow Pipelines, Airflow, or Metaflow) to templatize one training pipeline and instantiate it 10,000 times with different configs/segments.
- Bin similarly-sized jobs together, use K8s-based autoscaling node pools, and use spot instances — training jobs are cheap to retry, making them ideal spot candidates.

**Batch inference at 7.5T scale:**
- Partition the 750M-record universe (by segment/hash/region) and parallelize across the cluster.
- Reiterate: precompute the shared feature layer once, then each model does a lightweight scoring pass over its feature subset. This is the difference between a feasible design and an infeasible one.
- Emphasize fault tolerance: idempotent, checkpointable partitions; failed partitions retry without redoing the whole run; dead-letter handling for malformed records.

---

## 2. Technology Stack (with justification, not just naming tools)

| Layer | Choice | Why |
|---|---|---|
| ML frameworks | XGBoost / LightGBM (+ scikit-learn for smaller models) | Tabular data at this scale rarely needs deep learning; tree ensembles are fast, interpretable, and CPU-efficient — critical for cost at 10K models |
| Language | PySpark for pipelines, Python for model code | Distributed-first, huge ecosystem, data-scientist friendly |
| Feature store | Feast, or a custom lakehouse (Delta/Iceberg on S3) | Point-in-time joins, reuse across models, online/offline parity |
| Orchestration | Kubeflow Pipelines or Airflow (+Argo Workflows for K8s-native fan-out) | Templated DAGs, native parallelism, dependency graphs for model-to-model chains |
| Storage | S3 + Parquet/Delta/Iceberg, partitioned by segment/date | Columnar, compressible, supports time travel for reproducibility |
| Tracking/versioning | MLflow (+ DVC for data versioning) | Model registry, lineage, experiment tracking in one place |
| Serving | Batch: Spark jobs, not a serving layer at all. Real-time (if ever needed): KServe/Seldon | Don't over-engineer — this is a batch problem; save the serving mesh for the optional real-time extension |
| Monitoring | Evidently (drift) + Prometheus/Grafana (infra/ops) | Statistical drift detection separate from infra health metrics |
| IaC | Terraform | Standard, declarative, versionable infra |

**Be ready to defend:** why not deep learning (cost/latency at this record volume rarely justifies it for tabular data unless there's a proven lift), and why batch serving infra ≠ real-time serving infra (KServe is overkill/wrong tool for a nightly batch job).

---

## 3. Performance & Bottlenecks

**Bottlenecks to name proactively:**
- Feature computation redundancy (solved above — say it again, interviewers like consistency).
- Data skew across segments (some customer segments are much larger — leads to straggler tasks in Spark).
- Small-file problem if partitioning is too fine-grained.
- Wide feature vectors (30K columns) straining memory per executor — mitigate with columnar formats, feature subsetting, and avoiding unnecessary materialization of the full feature set.
- Cost — CPU/spot vs GPU tradeoffs, and the risk of over-provisioning for a once-daily peak load.

**Pros/cons to volunteer without being asked:**
- Pro: decoupling feature computation from model count scales sub-linearly with model growth.
- Con: shared feature pipeline becomes a single point of failure / bottleneck — mitigate with checkpointing and incremental recomputation.
- Con: batch-only design doesn't naturally extend to low latency — flag this as a known limitation, then bridge into Section 8.

**Next steps to prove scale:** propose a POC at 1% scale (100 models × 7.5M records) to validate the shared-feature-computation architecture and extrapolate cost/runtime linearly before committing to full build.

---

## 4. Scalability & Optimization

- **Training:** parallel job queues with concurrency caps, spot instances, autoscaling node pools, config-driven pipeline templates (one codebase, many parameter sets).
- **Inference parallelization:** partition by segment/hash, Spark-native parallelism across executors; Ray as an alternative for finer-grained, Python-native distributed scoring if Spark's JVM overhead becomes limiting.
- **Cost optimization techniques:** spot instances (training + non-urgent inference), reserved capacity for baseline load, batch queues to smooth demand spikes, compression + columnar storage to cut I/O, caching the shared feature layer so it's computed once and reused.
- **Frameworks for scale:** Spark as the default; Ray where more Python-native flexibility is needed for model-specific logic.

---

## 5. Governance & Compliance

- **Reproducibility:** pin data snapshot (Delta/Iceberg time travel or DVC), pin feature-pipeline version, pin code commit SHA, pin random seeds, log everything to MLflow.
- **Lineage:** MLflow registry + feature store metadata linking each model to the exact data snapshot, feature version, and code version that produced it.
- **Access control/audit:** IAM roles, row/column-level access policies on the lake, centralized audit logs, a metadata catalog (e.g. DataHub/Amundsen) for discoverability and compliance review.
- **Feature retirement/change management:** version the feature registry, run a deprecation window, notify all dependent model owners before removing a feature, keep backward-compatible fallbacks during transition.
- **Compliance (GDPR/CCPA/HIPAA):** encryption at rest/in transit, PII tokenization before features are computed, data-deletion propagation workflows (right to be forgotten), regional data residency controls.

---

## 6. Automation & CI/CD

- **Retraining triggers:** scheduled cadence + event-driven triggers from drift alerts.
- **Pre-deployment testing:** shadow scoring against production traffic, champion/challenger comparisons, backtesting against holdout data, automated statistical regression checks against the current production model.
- **Pipeline shape:** commit → unit tests → container build → training pipeline → validation gate → model registry → staged rollout → batch inference pipeline.
- **Model dependencies/ensembles:** express dependencies explicitly as a DAG (Airflow/Kubeflow task dependencies) so model B waits on model A's output; store the dependency graph in the metadata catalog so orchestration order is derivable, not hardcoded.
- **Self-service for data scientists:** a standardized model interface (e.g. MLflow's `pyfunc`) plus a templated, config-driven pipeline lets a data scientist register a new model without touching orchestration code — they submit config, CI handles the rest.

---

## 7. Monitoring & Observability

- **Drift detection:** Evidently or whylogs comparing production feature/prediction distributions to training baseline (PSI, KS-test), run on a schedule.
- **Alerting:** Prometheus/Alertmanager wired to Slack/PagerDuty; drift alerts can automatically trigger the retraining pipeline (closing the loop with Section 6).
- **Telemetry:** structured logging + OpenTelemetry tracing across pipeline stages, centralized in an ELK-style stack.
- **Business-facing observability:** a separate, curated dashboard layer (Grafana/Looker/Tableau) that translates technical drift/accuracy metrics into business KPIs stakeholders actually care about (revenue impact, conversion lift, false-positive cost).

---

## 8. Optional: Real-Time Extension

- **Online learning:** incremental updates need a streaming feature pipeline (Kafka + Flink or Spark Structured Streaming) feeding the same feature-store abstraction used in batch, to avoid train/serve skew.
- **Low-latency serving:** for a small subset of high-priority models only — KServe/Seldon/Triton with the online feature store for fast lookups. Don't try to make all 10,000 models real-time; that's a cost and complexity trap.
- **Streaming ingestion:** Kafka as the backbone, with the same feature transformation logic shared between batch and streaming paths (this reuse is the key design point — say it explicitly).

---

## Anticipated Tough Follow-Ups (rehearse these)

1. *"Why not just throw more compute at 7.5 trillion scoring operations?"* → Because the real cost is feature computation, not scoring; more compute doesn't fix a redundant architecture.
2. *"What if two models need feature transforms that conflict (different windowing, different fill logic)?"* → Feature groups are versioned per definition; models declare which version they consume, so conflicting definitions coexist without collision.
3. *"How do you know when to retrain vs. when drift is just noise?"* → Statistical significance thresholds (PSI/KS-test with defined bounds) plus a human-in-the-loop review gate before auto-triggering retraining in high-stakes segments.
4. *"What breaks first as you scale from 10,000 to 50,000 models?"* → The metadata/lineage catalog and orchestration scheduler, not the compute layer — say this to show you've thought about second-order bottlenecks.
5. *"How would you prove this before building it fully?"* → Small-scale POC (Section 3) at reduced scale, with linear extrapolation validated against real runtime/cost numbers before full commitment.

---

## One-Line Summary to Open With

*"The scale looks like a compute problem, but it's really an architecture problem — the design only works if feature computation is decoupled from model count, computed once, and reused across all 10,000 models."*
