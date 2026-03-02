# MedWatch Pipeline Architecture Diagram

```
+------------------------+     +------------------------+     +------------------------+
|                        |     |                        |     |                        |
|   Download Data        +---->+   Process Data         +---->+   Generate Features    |
|                        |     |                        |     |                        |
+------------------------+     +------------------------+     +-----------+------------+
                                                                          |
                                                                          |
                                                                          v
+------------------------+     +------------------------+     +------------------------+
|                        |     |                        |     |                        |
|   Generate Drift       |<----+   Create Drift Data    |<----+   Train Model          |
|   Features             |     |                        |     |                        |
|                        |     |                        |     |                        |
+------------+-----------+     +------------------------+     +-----------+------------+
             |                                                            |
             |                                                            |
             v                                                            v
+------------------------+                                   +------------------------+
|                        |                                   |                        |
|   Run Drift            |                                   |   Run Inference        |
|   Inference            |                                   |                        |
|                        |                                   |                        |
+------------+-----------+                                   +-----------+------------+
             |                                                           |
             |                                                           |
             v                                                           v
+------------------------+                                   +------------------------+
|                        |                                   |                        |
|   Drift Detection      +<----------------------------------+   Performance          |
|   Results              |          Compare                  |   Metrics              |
|                        |                                   |                        |
+------------------------+                                   +------------------------+

Standard Pipeline: Download → Process → Features → Train → Inference
Drift Pipeline:   Create Drift Data → Generate Drift Features → Run Drift Inference
```

## Data Flow Description

1. **Standard Pipeline Flow:**
   - Raw data is downloaded from source
   - Data is processed with engineering steps
   - Features are generated for training
   - Model is trained with optimization
   - Inference is run on standard data

2. **Drift Pipeline Flow:**
   - Drift data is created from processed data
   - Features are generated for drift data with the same transformations
   - Original model is used for drift inference
   - Results are compared to detect distribution shifts

3. **Key Integration Points:**
   - Features use consistent transformations between standard and drift pipelines
   - Same model is applied to both standard and drift data
   - Results comparison enables drift detection
   - Full end-to-end automation with ZenML orchestration 