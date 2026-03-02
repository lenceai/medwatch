# ZenML Pipeline Implementation

## Migration from Airflow to ZenML

* Previous version (4.3.1) used Apache Airflow for orchestration
* Version 5.0.0 migrates to ZenML for improved ML lifecycle management

## Pipeline Structure

```python
@pipeline(name="MedWatch_Pipeline_With_Drift")
def main_medwatch_pipeline_with_drift():
    # 1. Download data
    raw_data_loc = download_data_step()
    
    # 2. Process data
    processed_data_loc = process_data_step(data_path=raw_data_loc)
    
    # 3. Generate features
    features_loc = generate_features_step(processed_data_path=processed_data_loc)
    
    # 4. Create drift data
    drift_data_loc = create_drift_data_step(processed_data_path=processed_data_loc)
    
    # 5. Generate drift features
    drift_features_loc = generate_drift_features_step(drift_data_path=drift_data_loc)
    
    # 6. Train model
    trained_model_loc = train_model_step(features_path=features_loc)
    
    # 7a. Run inference on original data
    inference_results_loc = inference_step(
        model_path=trained_model_loc, 
        inference_data_path=features_loc
    )
    
    # 7b. Run inference on drift data
    drift_inference_results_loc = run_drift_inference_step(
        model_path=trained_model_loc,
        drift_features_path=drift_features_loc
    )
```

## Advantages of ZenML

* Better dependency management and reproducibility
* Improved caching for faster iterations
* Enhanced experiment tracking
* More flexible pipeline component reuse 