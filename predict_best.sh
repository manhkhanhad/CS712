python main.py predict \
  --train-file phase_1_data/train.txt \
  --eligible-file phase_1_data/vocab_eligible.txt \
  --predict-file phase_1_data/validation.txt \
  --checkpoint outputs/saved_best/checkpoints/bert-mlm-epoch=17-val_overall_score=0.0000-val_abs_acc=0.2581-val_rel_acc=0.6926.ckpt \
  --vocab-file outputs/best/vocab.json \
  --output-file outputs/validation_predictions.txt \
  --max-length 128 \
  --num-workers 0
