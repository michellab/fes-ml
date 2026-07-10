#!/bin/bash
#SBATCH --time=168:00:00      
#SBATCH --partition=main
#SBATCH --nodes=1           
#SBATCH --gres=gpu:1 

# Capture first positional argumnet
SCRIPT=$1
WINDOW=$2
SOLUTE=$3
SOLVENT=$4
DENSITY=$5
NITERATIONS=$6

python -u ../${SCRIPT}.py ${SCRIPT} ${WINDOW} --solute ${SOLUTE} --solvent ${SOLVENT} --density ${DENSITY} --niterations ${NITERATIONS} > ${SCRIPT}_${WINDOW}.output 2> ${SCRIPT}_${WINDOW}.errors
