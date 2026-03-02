python main.py predict \
  --train-file phase_1_data/train.txt \
  --eligible-file phase_1_data/vocab_eligible.txt \
  --predict-file phase_1_data/validation.txt \
  --checkpoint /common/home/users/m/mk.ngohuu.2024/research/CS712/outputs/checkpoints/bert-mlm-epoch=15-val_overall_score=0.0000-val_abs_acc=0.2536-val_rel_acc=0.6948.ckpt \
  --vocab-file /common/home/users/m/mk.ngohuu.2024/research/CS712/outputs/vocab.json \
  --output-file outputs/validation_predictions.txt \
  --max-length 64
