#!/bin/bash
#SBATCH --time=148:00:00  
#SBATCH --partition=main
#SBATCH --nodes=1       
#SBATCH --gres=gpu:1   

# Capture first positional argumnet
SCRIPT=$1
WINDOW=$2
SOLUTE=$3
NITERATIONS=$4

python -u ../${SCRIPT}.py ${SCRIPT} ${WINDOW} --solute ${SOLUTE} --niterations ${NITERATIONS} > ${SCRIPT}_${WINDOW}.output 2> ${SCRIPT}_${WINDOW}.errors
