#!/bin/bash

# Check if pandoc is installed
if ! command -v pandoc &> /dev/null; then
    echo "Error: pandoc is not installed. Please install it first."
    echo "You can install it with: apt-get install pandoc"
    exit 1
fi

# Make sure we're in the correct directory
cd "$(dirname "$0")"

# Generate the PowerPoint presentation
echo "Generating MedWatch 5.0.0 PowerPoint presentation..."
pandoc -o MedWatch_5.0.0_Presentation.pptx \
    slide_deck.md

echo "Done! Presentation saved as MedWatch_5.0.0_Presentation.pptx" 