This folder contains the conda environment file for **Windows** and **Linux** OS. 

## Prerequisites
1. Ensure conda is installed in your device. You can check by running `conda --version`. If conda is not installed you can do so by following [Installing conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).

### Setting up the environment (Windows)
1. Run the following commands:
   ```
   cd env/Windows
   conda env create -f deployment_streamlit.yml
   ```

## Setting up the environment (Linux)
1. Run the following commands:
   ```
   cd env/Linux
   conda env create -f deployment_streamlit.yml
   ```

## After installation
1. To check if the environment has been installed properly, run `conda info --envs`, you will see `deployment_streamlit` as one of the environments.
