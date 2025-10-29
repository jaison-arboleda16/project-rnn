# Proyecto RNN - Generador de Poesía en Español (LSTM, PyTorch)

Este repositorio contiene un prototipo para entrenar un generador de poesía en español con rima forzada usando un LSTM en PyTorch.

Arquitectura mínima entregada:
- `train.py`: preprocesa `poems.csv`, construye vocab y entrena el modelo (genera checkpoints en `checkpoints/`).
- `generate.py`: CLI para generar estrofas con esquema de rima (AABB, ABAB, ...).
- `model.py`: definicion del modelo (Embedding + LSTM + Linear).
- `utils.py`: utilidades de preprocesado, vocab y rutinas de rima y sampling.
- `requirements.txt`: dependencias mínimas.
- `quick_test.bat`: script rápido para ejecutar 1 epoch y generar 2 estrofas (Windows).
- `examples/samples.txt`: 10 ejemplos de salida incluidos.

Requisitos
--------
- Python 3.8+
- Instalar dependencias (recomendado en un entorno virtual):

    pip install -r requirements.txt

Uso rápido
---------
1. Coloca tu archivo `poems.csv` en la raíz del proyecto. El CSV debe tener columnas `author`, `content`, `title` o similar. El script detectará automáticamente la columna con más texto.
2. Entrenar (por defecto guarda checkpoints en `checkpoints/` y `vocab.json`):

    python train.py --csv poems.csv --epochs 6

3. Generar muestras (usa el checkpoint final o cualquiera guardado):

    python generate.py --model checkpoints/model_epoch_6.pt --vocab vocab.json --scheme AABB --stanzas 5

Parámetros interesantes
- `--rhyme_suffix_len`: longitud del sufijo usado para detectar rimas (default 3).
- `--force_rhyme`: (generate) forzar rima en la última palabra de cada verso.
- `--topk`, `--temp`: controles de sampling.

Quick test (Windows)
--------------------
Ejecuta `quick_test.bat` para un training pequeño (1 epoch) y generar 2 estrofas para verificación rápida.

Notas
-----
- El prototipo prioriza simplicidad y ejecutabilidad en CPU. Si tu dataset es grande, reduce `--epochs`, `--max_vocab` o `--batch_size`.
- `vocab.json` contiene mappings y `word2label` (palabra->etiqueta de rima). La generación asigna letras del esquema (A,B,...) a etiquetas reales presentes en el vocab.
