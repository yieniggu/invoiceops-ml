# InvoiceOps ML

Paquete mínimo y notebooks del curso. Los estudiantes entrenan modelos en notebooks (Colab, Jupyter local o VS Code), los registran en MLflow con un token emitido en InvoiceOps y los despliegan desde la aplicación (Modelos → Desplegar).

## Contenido

- `src/invoiceops_ml/` (lo que debe ser idéntico en notebooks, servidor y Model API):
  - `contract`: contrato `invoice-features-v2` (8 features punto en el tiempo), target `rejected` (`businessStatus == REJECTED`) y la función única `compute_features(factura, historial_previo)`.
  - `synthetic`: generador determinista (`GENERATOR_VERSION`; misma seed, mismo CSV byte a byte) y splits train/validation/test sin fuga temporal.
  - `connect`: lee las variables de entorno de la tabla de abajo (o los *Secrets* de Colab, o las credenciales guardadas por el notebook `00`), falla temprano con un mensaje claro, nunca imprime el token y consulta el workspace que el servidor asignó al token.
- `notebooks/`: `00_setup`, `01_dataset`, `02_training_pipeline`, `03_quality_gates`, `04_mlflow`, `05_deploy`. Una sola versión, completos, sin URL ni token fijos y **sin salidas guardadas**.

## Variables de entorno que se leen

| Variable | Quién la lee | Para qué |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `connect` | URL del servidor MLflow (`https://…`; `http://` solo para loopback con token). Obligatoria. |
| `MLFLOW_TRACKING_TOKEN` | `connect` y el cliente MLflow | Token personal de InvoiceOps (`mlflow:write`, requiere «Escribir y desplegar modelos» en el grupo). Obligatoria; nunca se imprime. |
| `INVOICEOPS_ML_ALLOW_LOCAL_STORE` | `connect` | Solo pruebas: `1` permite un almacén local (`sqlite:///…`) y exime del token. |
| `INVOICEOPS_ML_SPEC` | notebooks (celda de instalación) | Reemplaza la fuente de instalación de `invoiceops-ml` (wheel, otro ref, checkout local). |
| `INVOICEOPS_WORKDIR` | notebooks | Carpeta de trabajo (por defecto `invoiceops_work`; en Colab, `invoiceops_work` en Google Drive). |
| `MLFLOW_DISABLE_AGENT_HINT` | cliente MLflow | Opcional: silencia un aviso del cliente; este paquete no la lee. |

En Colab, `connect` busca `MLFLOW_TRACKING_URI` y `MLFLOW_TRACKING_TOKEN` en los *Secrets* (`google.colab.userdata`) cuando faltan en el entorno; hay que crearlos con esos nombres y activar el acceso del notebook.

En Colab cada notebook subido tiene su propio disco, así que los notebooks 01 a 04 montan Google Drive (Colab pide permiso la primera vez) y guardan la carpeta de trabajo en `MyDrive/invoiceops_work`. Si `INVOICEOPS_WORKDIR` está definida, esa ruta tiene prioridad y no se monta Drive.

### Credenciales guardadas (uso local)

`connect` resuelve la URL y el token en este orden: variables de entorno, *Secrets* de Colab y, al final, el archivo `~/.invoiceops/mlflow.json` (en la carpeta del usuario; JSON con `MLFLOW_TRACKING_URI` y `MLFLOW_TRACKING_TOKEN`). El archivo se usa solo si ninguna de las dos variables está definida, para no enviar un token guardado a una URL de otro origen; sus valores se exportan a `os.environ` (así los lee el cliente MLflow) y nunca se imprimen.

El notebook `00` lo crea: cuando no hay variables ni *Secrets* y la sesión es interactiva, pide la URL (sugerida `https://mlflow-invoiceops.aglai.dev`) con `input()` y el token con `getpass`, los verifica con `check_connection` y solo entonces los guarda (permisos `0600` en el archivo y `0700` en la carpeta donde el sistema los admite). Los notebooks `01` a `05` lo encuentran solos. Si el servidor rechaza el token guardado, volver a ejecutar `00` lo pide de nuevo y lo reemplaza; `connect.forget_credentials()` borra el archivo. Nunca se pregunta si hay variables definidas ni sin entrada interactiva (CI, `nbclient`): ahí se lanza el error de siempre.

## Para estudiantes

1. Genere un token en InvoiceOps (permiso `mlflow:write`, que requiere «Escribir y desplegar modelos» en el grupo). En Colab defina `MLFLOW_TRACKING_URI` y `MLFLOW_TRACKING_TOKEN` como *Secrets*; en local no hace falta: el notebook `00` pide la URL y el token una vez y los guarda (ver arriba). Las variables de entorno siguen funcionando y tienen prioridad.
2. Abra `00_setup.ipynb` y ejecute los notebooks en orden. El primero instala el paquete fijado si no está disponible. Si lo instala dentro de un kernel ya en marcha (Colab), imprime un aviso: reinicie el entorno de ejecución y vuelva a ejecutar `00` desde la primera celda.
3. Trabaje sobre una **copia** de los notebooks, nunca dentro de este repositorio: así Git no guarda sus salidas ni sus rutas (`mkdir -p ~/invoiceops-curso && cp -R notebooks ~/invoiceops-curso/notebooks`).

### Colab y la versión de Python

`invoiceops-ml` admite `>=3.12,<3.14`. En diciembre de 2026 el entorno por defecto de Colab pasó a Python 3.13; el servidor (Model API) y el entorno local siguen en 3.12. Todas las dependencias fijadas en `uv.lock` publican ruedas para 3.12 y 3.13, y la matriz de CI corre la suite rápida en ambas. Un modelo `.skops` entrenado en 3.13 se carga igual en el servidor con 3.12: skops guarda el estado de los objetos de scikit-learn, no código de Python. Si Colab vuelve a cambiar de versión, el notebook `00` se detiene al inicio con un mensaje que lo explica; el arreglo es un release con el rango ampliado y probado en la matriz de CI.

## Para el instructor

```bash
uv sync --all-groups
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

Las pruebas rápidas (por defecto) no ejecutan los notebooks. La ejecución de punta a punta de los seis notebooks es **opt-in** mediante el marcador `notebooks` y levanta un proceso MLflow desechable (sqlite en un directorio temporal):

```bash
uv run pytest -q -m notebooks
```

`uv run pytest -q -m ""` ejecuta todo. La CI corre la suite rápida en Linux y macOS arm64 (el hash dorado del generador debe coincidir en ambos) y, en un job aparte, los notebooks `00…05` con `nbmake` contra un servidor MLflow real, y otro job que levanta JupyterLab con el grupo `teaching` y comprueba que sirve la página, un archivo estático y el favicon (`uv run --group teaching python scripts/smoke_jupyterlab.py`, también ejecutable en local).

- **Notebooks sin salidas.** `nbstripout` borra salidas y contadores de ejecución. Instálelo como hook con `pre-commit install` (`.pre-commit-config.yaml`); la CI falla si algún notebook trae salidas (`nbstripout --verify`) y `tests/test_notebooks.py` lo comprueba. Para limpiar a mano: `uv run nbstripout notebooks/*.ipynb`.
- **Instalación.** Cada notebook instala el paquete (si no está importable) desde `DEFAULT_PACKAGE_SPEC`, una línea marcada en la primera celda de código, fijada al archivo `.zip` del tag del repositorio público (`invoiceops-ml @ https://github.com/yieniggu/invoiceops-ml/archive/refs/tags/vX.Y.Z.zip`). `tests/test_notebooks.py` exige que las seis líneas sean idénticas y que el tag sea `v` + la versión de `pyproject.toml`. No requiere `git` en el entorno del estudiante.
- Para pruebas sin servidor, `INVOICEOPS_ML_ALLOW_LOCAL_STORE=1` permite un `MLFLOW_TRACKING_URI` local (`sqlite:///...`). Sin esa variable, solo se aceptan URLs `http(s)://`.
- Versiones fijadas: `mlflow==3.16.1` (igual que el servidor), `scikit-learn==1.9.1`, `skops==0.14.0`, `pandas==3.0.5`, `numpy==2.5.3`.
- La seed del dataset oficial de validación del servidor no se distribuye: el generador solo recibe una seed como parámetro.

### Publicar una versión nueva (release)

1. Suba la versión en `pyproject.toml` (`X.Y.Z`) y, en los seis notebooks, cambie `vX.Y.Z` en la URL del `.zip` de la línea `DEFAULT_PACKAGE_SPEC`. Ejecute `uv lock` y `uv run pytest -q` (el test del tag falla si no coinciden).
2. Haga el commit y espere la aprobación del cambio.
3. Suba el commit a `main` (`git push origin main`) y **espere el CI en verde**. Solo entonces cree el tag **en este clon de desarrollo, antes de desplegar**, y súbalo: `git tag vX.Y.Z` y luego `git push origin vX.Y.Z`. Un tag sobre un commit sin CI verde publicaría una versión sin validar.
4. El push del tag dispara `.github/workflows/release-check.yml`: instala la spec por defecto del notebook `00` en un entorno limpio, sin este repositorio, y ejecuta los notebooks `00` a `05`, en orden, contra un MLflow de CI. También se puede lanzar a mano (*Run workflow*). No entregue los notebooks a los estudiantes hasta que pase.
5. En el servidor, `git -C /opt/invoiceops/ml describe --tags --exact-match` debe devolver ese mismo tag (ver el preflight de `dev/tickets/MLOPS-07_plan.md`).

### Decisiones del contrato

- `supplier_prior_rejected_ratio` usa como denominador solo las facturas previas resueltas (APPROVED + REJECTED); ver la docstring de `contract.py`.
- **Punto en el tiempo.** `compute_features` espera los estados de las facturas previas **tal como estaban en el `createdAt` de la factura evaluada**. La app manda los estados actuales al puntuar justo después de crear la factura: en operación normal coinciden con los de `createdAt` salvo segundos, pero durante una caída de la Model API el trabajo se reintenta y el desfase puede llegar a la antigüedad máxima del trabajo (24 h por defecto (`PREDICTION_MAX_JOB_AGE_MS`, configurable hasta 30 días)). El `/predict` de la Model API acepta solo estados actuales y rechaza con 422 `decidedAt` en las facturas previas. Para reconstruir historia con estados finales, cada previa puede traer `decidedAt`: si es mayor o igual al `createdAt` evaluado cuenta como `PENDING` (sigue contando como previa, pero no entra en la tasa de rechazo). El generador sintético usa esa regla.
- `compute_features` valida `businessStatus` contra `BUSINESS_STATUSES` y lanza `ValueError` ante cualquier otro valor.
- Clave de proveedor (`supplier_key`): NFKC, `str.lower()`, split por el conjunto explícito de espacios de `str.isspace()` y unión con un espacio. El backend de invoiceops-app tiene una copia en JS. Ambos se validan con `tests/fixtures/supplier_key_vectors.json`, que debe ser **byte a byte idéntico** en los dos repositorios (`sha256 5c8f517c91dc773c29d359ae1e4a86b485be8cc321caab673e6511442d74d843`, fijado en `tests/test_fixtures.py`; formato canónico `json.dumps(datos, indent=1, ensure_ascii=True)` más un salto de línea final).
- `tests/fixtures/feature_vectors.json` fija, con factura y previas de entrada y las 8 features de salida, lo que `compute_features` debe devolver; el worker de la app lo usa para comprobar que su carga útil produce los mismos valores.
- El generador sintético fija su salida con `GENERATOR_VERSION` y un hash sha256 dorado (`tests/test_synthetic.py`) estable en macOS arm64 y Linux: los valores que dependen de `libm` (`exp`, `log`) se redondean a 9 decimales antes de usarse. Cualquier cambio de su salida exige subir `GENERATOR_VERSION` y actualizar el hash en el mismo commit.
