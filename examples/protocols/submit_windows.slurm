#!/bin/bash
# Run the windows of a protocol as a Slurm array: one window in each job.
#
# Set --array to 0-(windows - 1). For example, hydration_benzene.yaml has 11 windows:
#   sbatch --array=0-10 submit_windows.slurm hydration_benzene.yaml
# With legs, job k runs window k of both legs.
#
# When all jobs are complete, compute the free energy:
#   fes-ml analyse hydration_benzene.yaml
# Or submit the analysis so that it starts after the array:
#   sbatch --dependency=afterok:<array job ID> --wrap "fes-ml analyse hydration_benzene.yaml"
#
# A job that you submit again continues its window from the last checkpoint. It does not run a
# complete window again.
#
# This script is for protocols with independent windows. Replica exchange and switching run in
# one job: use "fes-ml run X.yaml" without --window.
#
#SBATCH --job-name=fes-ml
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=fes-ml_%A_%a.out

set -euo pipefail

PROTOCOL=${1:?give the protocol file, for example: sbatch --array=0-10 submit_windows.slurm hydration_benzene.yaml}

# Activate the environment that has fes-ml, for example:
# eval "$(micromamba shell hook --shell bash)"
# micromamba activate fes-ml

# --no-analysis: the analysis runs once, when all windows are complete.
fes-ml run "$PROTOCOL" --window "$SLURM_ARRAY_TASK_ID" --no-analysis
