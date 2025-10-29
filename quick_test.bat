@echo off
REM quick_test: Entrena 1 epoch y genera 2 estrofas para verificación rápida
python -u train.py --epochs 1 --batch_size 32
if %ERRORLEVEL% neq 0 (
  echo Training failed
  exit /b %ERRORLEVEL%
)
python -u generate.py --model checkpoints/model_epoch_1.pt --vocab vocab.json --scheme AABB --stanzas 2 --lines_per_stanza 4 --max_words 10 --out samples.txt
if %ERRORLEVEL% neq 0 (
  echo Generation failed
  exit /b %ERRORLEVEL%
)
echo Quick test finished. See samples.txt
