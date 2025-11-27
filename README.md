This folder contains the source code for the MAML Fundus Domain Adaptation project.

## How to Run

1.  **Install Dependencies**:
    Ensure you have Python 3.9+ and install the requirements:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Experiment**:
    Use the provided PowerShell script to start the training with the improved configuration (Instance Norm + MixStyle + ANIL).
    ```powershell
    .\run_experiment.ps1
    ```

## File Descriptions

*   `main.py`: Main entry point for training and testing.
*   `maml.py`: Implementation of the MAML algorithm and network architecture.
*   `data_generator.py`: Handles data loading and batch generation.
*   `utils.py`: Utility functions for normalization, MixStyle, and layers.
*   `run_experiment.ps1`: Script to run the experiment with optimal hyperparameters.
