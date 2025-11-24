#!/bin/bash


echo "Starting OCR Preprocessing Pipeline Docker Container..."

# Check if input directory exists
if [ ! -d "data/input_images" ]; then
    echo "Error: data/input_images directory not found!"
    mkdir -p data/input_images
    echo "Created data/input_images directory. Please add images and run again."
    exit 1
fi

# Create output directory if not exists
mkdir -p output/preprocessed_images

# Run docker container with proper resource limits
docker run -it --rm \
  --network host \
  --memory="4g" --memory-swap="6g" \
  --cpus="2" \
  -v $(pwd)/data/input_images:/app/data/input_images \
  -v $(pwd)/output/preprocessed_images:/app/output/preprocessed_images \
  ocr-preprocessing-pipeline

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "Pipeline completed successfully!"
    echo "Output files are in: output/preprocessed_images/"
    ls -lh output/preprocessed_images/
else
    echo ""
    echo " Pipeline failed with error code $?"
fi
