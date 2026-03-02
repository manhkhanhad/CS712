#!/bin/bash

#################################################
## TEMPLATE VERSION 1.01                       ##
#################################################
## ALL SBATCH COMMANDS WILL START WITH #SBATCH ##
## DO NOT REMOVE THE # SYMBOL                  ##
#################################################

#SBATCH --nodes=1                   # How many nodes required? Usually 1
#SBATCH --cpus-per-task=20           # Number of CPU to request for the job
#SBATCH --mem=64GB                 # How much memory does your job require?
#SBATCH --gres=gpu:1                # Do you require GPUS? If not delete this line
#SBATCH --time=02-00:00:00         # How long to run the job for? Jobs exceed this time will be terminated
                                # Format <DD-HH:MM:SS> eg. 5 days 05-00:00:00
                                # Format <DD-HH:MM:SS> eg. 24 hours 1-00:00:00 or 24:00:00
#SBATCH --mail-type=END,FAIL  # When should you receive an email?
#SBATCH --output=run_logs/%x.%j.out          # Where should the log files go?
                                # You must provide an absolute path eg /common/home/module/username/
                                # If no paths are provided, the output file will be placed in your current working directory
#SBATCH --requeue                   # Remove if you do not want the workload scheduler to requeue your job after preemption
#SBATCH --constraint="3090"
################################################################
## EDIT AFTER THIS LINE IF YOU ARE OKAY WITH DEFAULT SETTINGS ##
################################################################

#SBATCH --partition=researchshort                 # The partition you've been assigned
#SBATCH --qos=research-1-qos       # What is the QOS assigned to you? Check with myinfo command
#SBATCH --mail-user=mk.ngohuu.2024@phdcs.smu.edu.sg # Who should receive the email notifications
#SBATCH --job-name=mlm     # Give the job a name

#################################################
##            END OF SBATCH COMMANDS           ##
#################################################

# Purge the environment, load the modules we require.
# Refer to https://violet.scis.dev/docs/Advanced%20settings/module for more information
module purge
module load CUDA/12.8.0
eval "$(conda shell.bash hook)"
conda activate khanhnhm


# python main.py train --train-file phase_1_data/train.txt --eligible-file phase_1_data/vocab_eligible.txt --output-dir outputs

python main.py predict \
  --train-file phase_1_data/train.txt \
  --eligible-file phase_1_data/vocab_eligible.txt \
  --predict-file phase_1_data/validation.txt \
  --checkpoint /common/home/users/m/mk.ngohuu.2024/research/CS712/outputs/checkpoints/bert-mlm-epoch=39-val_abs_acc=0.2196.ckpt \
  --vocab-file /common/home/users/m/mk.ngohuu.2024/research/CS712/outputs/vocab.json/outputs/vocab.json \
  --output-file outputs/validation_predictions.txt
