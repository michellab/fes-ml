#!/bin/bash
export FES_ML_LOG_LEVEL="DEBUG"
export FES_ML_DEBUG_LEVEL=1

# Define input
NUM_WINDOWS=5
SCRIPT="ml_mm_vacuum"
SOLUTE="c1ccccc1"
NITERATIONS=6000

# Loop to submit jobs
for i in $(seq 0 $NUM_WINDOWS); do
    # Create a unique job name for each submission
    WINDOW=$i

    OUTPUT_DIR=OUTPUT_$i
    mkdir $OUTPUT_DIR
    cd $OUTPUT_DIR
    echo "Submitting window $i"

    # Submit the job
    sbatch -J ${WINDOW}_${SCRIPT} ../submit_fes_window.slurm ${SCRIPT} ${WINDOW} ${SOLUTE} ${NITERATIONS}

    cd ..
done
