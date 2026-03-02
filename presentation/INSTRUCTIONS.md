# MedWatch 5.0.0 Presentation Instructions

This directory contains a complete PowerPoint presentation for the MedWatch 5.0.0 pipeline. The presentation is organized in Markdown files that can be easily edited and converted to PowerPoint format.

## File Structure

- `title_slide.md`: Title slide
- `overview.md`: Project overview and problem statement
- `architecture.md`: Pipeline architecture and components
- `drift_detection.md`: Drift detection capabilities
- `zenml_pipeline.md`: ZenML pipeline implementation
- `results.md`: Results and business impact
- `generate_ppt.sh`: Script to generate the PowerPoint file

## Generating the PowerPoint Presentation

To generate the PowerPoint file, run the following command:

```bash
cd pipeline/5.0.0/presentation
./generate_ppt.sh
```

This will create a file named `MedWatch_5.0.0_Presentation.pptx` in the same directory.

## Requirements

- pandoc (required for generating the PowerPoint)
- Installed with: `apt-get install pandoc`

## Customization

You can customize the presentation by editing the Markdown files. After editing, regenerate the PowerPoint file using the script.

Some potential customizations:
- Add actual performance metrics to the results slide
- Include screenshots of the pipeline in action
- Add company-specific branding and logos

## Location

This presentation is integrated with the pipeline/5.0.0 codebase for better maintainability. This ensures that the presentation stays aligned with the actual implementation it describes. 