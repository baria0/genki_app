#!/bin/bash

# Create virtual environment
python3 -m venv venv

# Confirm creation
if [ -d "venv" ]; then
    echo "Virtual environment 'venv' created successfully."
else
    echo "Failed to create virtual environment."
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check if requirements.txt exists
if [ -f "requirements.txt" ]; then
    echo "Installing dependencies from requirements.txt..."
    pip install --upgrade pip  # Optional: upgrade pip
    pip install -r requirements.txt

    if [ $? -eq 0 ]; then
        echo "Dependencies installed successfully."
    else
        echo "Error occurred during dependencies installation."
        deactivate
        exit 1
    fi
else
    echo "No requirements.txt found. Skipping dependency installation."
fi

# Deactivate environment after setup
deactivate

echo "Setup complete."
