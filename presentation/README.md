# MedWatch 5.0.0 Presentation

This directory contains files for a PowerPoint presentation about the MedWatch 5.0.0 machine learning pipeline.

## Presentation Structure

1. `title_slide.md` - Title slide with project name
2. `overview.md` - Overview of the MedWatch project
3. `architecture.md` - Pipeline architecture and components
4. `drift_detection.md` - Drift detection capabilities
5. `zenml_pipeline.md` - ZenML pipeline implementation
6. `results.md` - Results and benefits

## Converting to PowerPoint

You can convert these markdown files to PowerPoint using the included script:

```bash
cd pipeline/5.0.0/presentation
./generate_ppt.sh
```

This will create a file named `MedWatch_5.0.0_Presentation.pptx` in the same directory.

## Organization

This presentation is located in the pipeline/5.0.0 directory to keep it with the codebase it describes. This helps maintain a clear connection between the presentation and the actual implementation. 