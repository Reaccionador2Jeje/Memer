# Memer A2 — primera campaña de entrenamiento

Esta campaña prepara un corpus semilla en español para el Transformer nativo de Memer.
Incluye conversación general, fundamentos de programación, Linux y conceptos del ecosistema AtDev.

## Archivos
- datasets/memer-es-train.txt: documentos de entrenamiento; cada línea es un documento independiente.
- datasets/memer-es-validation.txt: ejemplos reservados para evaluación, no se usan para actualizar pesos.
- scripts/train-memer-a2.sh: configuración conservadora para equipos modestos.

## Ejecutar en Linux
Desde la raíz del repositorio, con Python 3.10 o posterior:

```bash
bash scripts/train-memer-a2.sh
```

El lanzador configura `PYTHONPATH` directamente, por lo que no requiere instalar dependencias adicionales.
El checkpoint se escribe en `artifacts/memer-a2-seed.json`.
Se puede cambiar el destino con `MEMER_OUTPUT=/ruta/modelo.json`.

Para una primera prueba aún más corta:

```bash
MEMER_EPOCHS=1 bash scripts/train-memer-a2.sh
```

## Configuración
El script usa dimensión 8, dos cabezas, una capa, dimensión feed-forward 16,
bloque 48, lote 1 y dos épocas. Es una configuración de prueba pequeña para CPU
y memoria limitada. El entrenamiento puro en Python puede tardar; no ejecutes
varias campañas simultáneamente.

## Evaluación
El CLI informa la pérdida por época y la pérdida de validación. Compara ambas:
una pérdida de entrenamiento descendente es una señal de aprendizaje del corpus,
pero no demuestra competencia conversacional. Revisa muestras generadas y prueba
preguntas que no estén copiadas literalmente del corpus.

## Limitaciones importantes
Este corpus es una semilla didáctica pequeña, no un dataset suficiente para un
asistente general. El modelo byte-level también necesita muchas más secuencias
para producir español fluido. No se debe publicar el checkpoint como modelo
competente sin evaluaciones adicionales. Amplía el corpus con textos propios,
correctos, autorizados y variados; conserva validación separada.
