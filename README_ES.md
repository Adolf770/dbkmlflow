# dbkmlflow

Un cliente de alto nivel para gestionar el ciclo de vida de ML con MLflow,
utilizable con un backend de MLflow local o autoalojado, o con Databricks
Unity Catalog.

## Características

- Una única fachada (`MLflowManager`) para experimentos, runs, registro de
  modelos, alias y operaciones de ciclo de vida (promover, comparar,
  revertir).
- Funciona tanto contra MLflow open-source puro (por ejemplo `sqlite:///`)
  como contra Databricks Unity Catalog: el mismo código, apuntando a un
  backend distinto.
- Todos los métodos públicos usan argumentos solo por palabra clave (salvo
  un primer argumento posicional obvio, como el modelo o el nombre del
  modelo), de modo que las llamadas se autodescriben y son inmunes a errores
  de orden de argumentos.
- Tipado (`py.typed` se incluye en el wheel) y cubierto por una suite de
  tests honesta que corre contra un backend real de MLflow, no contra un
  cliente simulado.

## Instalación

```bash
pip install dbkmlflow
```

## Configuración

### MLflow local o autoalojado

No se necesita ninguna cuenta de Databricks. Apunta el manager a cualquier
backend soportado por MLflow, por ejemplo un archivo SQLite local:

```python
from dbkmlflow import MLflowManager

manager = MLflowManager(tracking_uri="sqlite:///mlflow.db")
```

Si solo se indica `tracking_uri`, el registro de modelos usa por defecto ese
mismo backend — no hace falta un `registry_uri` aparte para uso local. La
única excepción es Databricks: `tracking_uri="databricks"` resuelve al
registro `databricks-uc`, no a `databricks`, así que ahí se deja que MLflow
aplique su propio mapeo en lugar de adivinarlo.

> **Los nombres de modelo deben ser de tres niveles siempre.**
> `catalog.schema.model` se exige en todos los backends, incluido SQLite
> local — ver [Nombrado de modelos](#el-nombrado-de-modelos-se-exige-siempre).
> Todos los ejemplos usan `main.default.<nombre>`; sustituye por tu propio
> catálogo y esquema.

### Databricks Unity Catalog

Ambas variables de entorno son obligatorias. Sin `MLFLOW_REGISTRY_URI=databricks-uc`,
los modelos se registran (log) en Databricks pero nunca llegan a registrarse
(register) en Unity Catalog — quedan como simples artefactos de un run:

```bash
export DATABRICKS_HOST="https://<tu-instancia-de-databricks>"
export DATABRICKS_TOKEN="<tu-token-de-acceso-personal>"
export MLFLOW_TRACKING_URI="databricks"
export MLFLOW_REGISTRY_URI="databricks-uc"
```

Con esto configurado, `MLflowManager()` (sin argumentos) las toma
automáticamente. Unity Catalog también exige que los nombres de modelo
registrado usen la forma de tres niveles `catalog.schema.model`, y que cada
versión registrada lleve una signature — `dbkmlflow` valida ambas cosas antes
de que la llamada llegue a Databricks, de modo que los fallos son inmediatos
y se explican por sí mismos en vez de aparecer como un rechazo genérico del
backend.

### Gobernanza de etiquetas (opcional)

Por defecto no se exige ninguna etiqueta — una biblioteca pública no debe
rechazar la primera llamada de alguien por nombres de etiqueta que ella misma
inventó. Para exigir un conjunto concreto en tu equipo:

```python
manager = MLflowManager(required_tags={"owner", "project"})
```

o `export DBKMLFLOW_REQUIRED_TAGS="owner,project"`. `start_run(..., tags=...)`
y `set_tags(...)` lanzan entonces `ConfigurationError` si falta alguna
etiqueta requerida, antes de escribir nada.

### Alias por defecto (opcional)

**No hay alias por defecto.** Un modelo registrado sin `alias=` explícito
obtiene una versión y ningún alias — la biblioteca no inventa una convención
de nombres por ti. (La versión 0.1.0 aplicaba `developer` en silencio; se
eliminó.)

Para que se aplique uno automáticamente:

```python
manager = MLflowManager(default_alias="challenger")
```

o `export DBKMLFLOW_DEFAULT_ALIAS="challenger"`. Cuando está configurado,
`log_model(...)`, `log_pyfunc_model(...)` y `track(...)` lo aplican siempre
que se omita `alias=`. La precedencia es: argumento `alias=` → `default_alias`
→ sin alias.

Una asimetría que conviene conocer: **`rollback()` asume `alias="champion"`**
— es el único método con un alias por defecto incorporado, porque revertir es
una operación de producción. Si tu alias productivo se llama de otra forma,
pásalo explícitamente o el rollback fallará buscando un alias inexistente.

## Seguridad en hilos (thread safety)

**No es thread-safe.** El run activo de MLflow es un estado global a nivel de
proceso, y las funciones `log_model` de cada flavor (`mlflow.sklearn.log_model`,
etc.) no reciben un run id — siempre actúan sobre el run que esté activo en
ese momento. `MLflowManager` acota las URIs de tracking/registry de MLflow
alrededor de cada llamada para que varios *managers* en un mismo proceso no
se pisen la configuración entre sí, pero eso no puede hacer seguras las
ejecuciones *concurrentes* en hilos distintos: usa un manager, y un run a la
vez, por proceso.

---

## Ejemplos de uso: MLflow local (SQLite)

### Inicio rápido — entrenar, registrar, cargar y predecir

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dbkmlflow import MLflowManager

X = pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6]})
y = pd.Series([1.0, 2.0, 3.0])
model = RandomForestRegressor(n_estimators=10).fit(X, y)

manager = MLflowManager(tracking_uri="sqlite:///mlflow.db")

manager.start_run(experiment_name="demo")
manager.log_params({"n_estimators": 10})
manager.log_metrics({"r2": 0.95})
version = manager.log_model(
    model,
    artifact_path="model",
    flavor="sklearn",
    registered_model_name="main.default.demo_model",
    alias="champion",
    input_example=X.head(1),
)
manager.end_run()
print("versión registrada:", version.version)

loaded_model, metadata = manager.load_model("main.default.demo_model", alias="champion")
print("predicciones:", loaded_model.predict(X.head(1)))
print("versión cargada:", metadata["model_info"]["version"])
```

`dbkmlflow` deduce automáticamente el flavor correcto de MLflow (como `sklearn`, `xgboost`, o `lightgbm`) inspeccionando el módulo de tu modelo, por lo que ya no necesitas pasar `flavor="sklearn"`. Si lo prefieres, todavía puedes pasar etiquetas estándar como `"RandomForest"` y se mapeará correctamente.

### Usando el helper singleton

Para un manager compartido en vez de una variable local, usa el helper
singleton en lugar de construir `MLflowManager` directamente:

```python
from dbkmlflow import get_mlflow_manager, reset_manager

manager = get_mlflow_manager(tracking_uri="sqlite:///mlflow.db")
# ... más adelante, en el mismo proceso, desde cualquier lugar:
manager = get_mlflow_manager()  # devuelve la misma instancia
reset_manager()  # termina cualquier run activo y lo limpia, para que la
                  # siguiente llamada pueda reconfigurar (por ejemplo en
                  # tests, entre entornos)
```

### Usando como context manager

```python
from dbkmlflow import MLflowManager

manager = MLflowManager(tracking_uri="sqlite:///mlflow.db")
with manager.run(experiment_name="ctx_demo"):
    manager.log_params({"learning_rate": 0.01})
    manager.log_metrics({"accuracy": 0.92})
    version = manager.log_model(
        model,
        artifact_path="model",
        registered_model_name="main.default.ctx_model",
        alias="champion",
        input_example=X.head(1),
    )
# end_run() se llama automáticamente al salir del contexto
```

### Decorador y Autologging

`@track` envuelve una función de entrenamiento: inicia el run, la ejecuta y
lo termina — incluso cuando la función lanza una excepción.

```python
manager = MLflowManager(tracking_uri="sqlite:///mlflow.db")

@manager.track(experiment_name="demo")
def train_model(X, y):
    manager.log_metrics({"r2": 0.95})
    return RandomForestRegressor().fit(X, y)

model = train_model(X, y)
```

Para registrar el modelo en la misma llamada, añade `registered_model_name`
**y** un `input_example` (o `signature`) — registrar sin uno de ellos se
rechaza, así que el decorador también lo necesita:

```python
@manager.track(
    experiment_name="demo",
    registered_model_name="main.default.modelo_trackeado",
    alias="challenger",
    input_example=X.head(1),          # obligatorio al registrar
)
def train_model(X, y):
    return RandomForestRegressor().fit(X, y), {"r2": 0.95}
```

Devuelve el modelo solo, o una tupla `(modelo, métricas)` — el diccionario de
métricas se registra automáticamente antes de registrar el modelo.

Para habilitar el autologging del framework, llama a `manager.autolog()`
antes de entrenar; reenvía a `mlflow.autolog()` dentro del scope del manager.

---

## Ejemplos de uso: Databricks Unity Catalog

### Configuración

```bash
# Configura estas variables de entorno antes de ejecutar tu script:
export DATABRICKS_HOST="https://adb-1234567890.12.azuredatabricks.net"
export DATABRICKS_TOKEN="dapi1234567890abcdef"
export MLFLOW_TRACKING_URI="databricks"
export MLFLOW_REGISTRY_URI="databricks-uc"
```

### El nombrado de modelos se exige siempre

Los nombres de modelo registrado **deben** usar la forma de tres niveles
`catalog.schema.model` en todos los backends: Unity Catalog, un servidor
propio o SQLite local. Es deliberado: se trata de un lineamiento de
nombrado, no de un tecnicismo de Unity Catalog. Si en local se aceptara
`mi_modelo` mientras producción exige `main.default.mi_modelo`, las
ejecuciones locales dejarían de predecir lo que producción acepta y el
fallo aparecería recién al desplegar.

```python
manager.log_model(model, artifact_path="model",
                  registered_model_name="mi_modelo")                # ConfigurationError
manager.log_model(model, artifact_path="model",
                  registered_model_name="main.default.mi_modelo")   # OK
```

Los proyectos que no adopten el lineamiento pueden relajarlo por manager:

```python
MLflowManager(uc_validation="auto")   # tres niveles solo en Unity Catalog
MLflowManager(uc_validation="never")  # sin verificación estructural
```

### Entrenar y registrar un modelo

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dbkmlflow import MLflowManager

X = pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6]})
y = pd.Series([1.0, 2.0, 3.0])
model = RandomForestRegressor(n_estimators=10).fit(X, y)

# Las variables de entorno se toman automáticamente — no se necesitan argumentos
manager = MLflowManager()

manager.start_run(experiment_name="/Users/user@company.com/demo")
manager.log_params({"n_estimators": 10})
manager.log_metrics({"r2": 0.95})
version = manager.log_model(
    model,
    artifact_path="model",
    flavor="sklearn",
    registered_model_name="mi_catalogo.mi_esquema.demo_model",  # Nombre de tres niveles obligatorio
    alias="champion",
    input_example=X.head(1),  # Obligatorio para Unity Catalog
)
manager.end_run()
print("Versión registrada:", version.version)
```

### Cargar un modelo desde Unity Catalog

```python
from dbkmlflow import MLflowManager

manager = MLflowManager()

loaded_model, metadata = manager.load_model(
    "mi_catalogo.mi_esquema.demo_model",
    alias="champion",
)
print("predicciones:", loaded_model.predict(X.head(1)))

# O cargar por número de versión específico:
loaded_model, metadata = manager.load_model(
    "mi_catalogo.mi_esquema.demo_model",
    version=1,
)
```

### URIs explícitas (sin variables de entorno)

```python
from dbkmlflow import MLflowManager

manager = MLflowManager(
    tracking_uri="databricks",
    registry_uri="databricks-uc",
)
```

---

## Ciclo de vida del modelo: alias, promoción, comparación, rollback

```python
# Apuntar un alias a una versión concreta, o moverlo entre alias.
manager.set_alias("main.default.demo_model", alias="challenger", version=2)
manager.promote("main.default.demo_model", from_alias="challenger", to_alias="champion")
manager.delete_alias("main.default.demo_model", alias="challenger")

# Comparar el challenger contra el champion actual y promover si es mejor.
# Esto envuelve compare_models y promote en una sola llamada.
promoted = manager.compare_and_promote(
    "main.default.demo_model",
    metric="r2",
    higher_is_better=True,
    champion_alias="champion",
    challenger_alias="challenger"
)

# Revertir @champion a la versión anterior más reciente que no esté
# marcada como defectuosa.
manager.rollback("main.default.demo_model", reason="deriva de precisión en producción")

# Params, métricas y tags de una versión o alias concreto.
metadata = manager.get_model_metadata("main.default.demo_model", alias="champion")
```

`compare_models` y `compare_and_promote` nunca promueven silenciosamente ante un
fallo del backend: se exige una ausencia genuinamente confirmada del alias de
champion antes de promover un challenger por defecto.

## Descargar y guardar artefactos

```python
# Descargar los artefactos de una versión registrada a un directorio local.
local_path = manager.download_model_artifacts(
    "main.default.demo_model", alias="champion", dst_path="./downloaded_model"
)

# Guardar un modelo en un directorio local sin tocar el registro en absoluto.
# Este es un método estático y puede llamarse directamente en la clase.
MLflowManager.save_local(
    model, path="./local_model", metrics={"r2": 0.95}
)
# Volver a ejecutar contra la misma ruta falla por defecto (MLflow exige un
# destino vacío); pasa overwrite=True para reemplazarlo.
MLflowManager.save_local(
    model, path="./local_model", overwrite=True
)
```

> **Nota:** Por seguridad, `save_model_locally` rechaza sobreescribir rutas
> peligrosas (`.`, directorio home, raíz del sistema de archivos) incluso
> cuando se pasa `overwrite=True`.

## Modelos personalizados (pyfunc)

```python
version = manager.log_pyfunc_model(
    my_python_model,
    artifact_path="model",
    config={"threshold": 0.5},
    registered_model_name="main.default.custom_model",
    alias="champion",
    input_example=X.head(1),
)
```

## Ejemplo completo de flujo de trabajo (local)

Aquí un ejemplo completo de pipeline de entrenamiento usando un backend SQLite local:

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from dbkmlflow import MLflowManager

# 1. Preparar datos
X = pd.DataFrame({
    "feature_1": range(100),
    "feature_2": range(100, 200),
    "feature_3": [x * 0.5 for x in range(100)],
})
y = pd.Series([x * 2.1 + 3 for x in range(100)])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 2. Entrenar modelo
model = RandomForestRegressor(n_estimators=50, max_depth=10)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# 3. Calcular métricas
r2 = r2_score(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

# 4. Registrar con MLflow
manager = MLflowManager(tracking_uri="sqlite:///mlflow.db")

manager.start_run(experiment_name="training_pipeline")
manager.log_params({"n_estimators": 50, "max_depth": 10})
manager.log_metrics({"r2": r2, "mse": mse})

version = manager.log_model(
    model,
    artifact_path="model",
    flavor="sklearn",
    registered_model_name="main.default.production_model",
    alias="challenger",
    input_example=X_train.head(1),
)
manager.end_run()

# 5. Comparar contra champion y promover si es mejor
result = manager.compare_models(
    "main.default.production_model", metric="r2", higher_is_better=True
)
if result.should_promote:
    manager.promote(
        "main.default.production_model", from_alias="challenger", to_alias="champion"
    )
    print(f"¡Versión {result.challenger_version} promovida a champion!")
else:
    print(f"El challenger (r2={result.challenger_metric:.4f}) no superó al "
          f"champion (r2={result.champion_metric:.4f})")

# 6. Descargar modelo champion localmente para servir
local_path = manager.download_model_artifacts(
    "main.default.production_model", alias="champion", dst_path="./serving_model"
)
print(f"Modelo champion descargado en: {local_path}")
```

## Ejemplo completo de flujo de trabajo (Databricks Unity Catalog)

```python
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

from dbkmlflow import MLflowManager

# Las variables de entorno deben estar configuradas:
# DATABRICKS_HOST, DATABRICKS_TOKEN, MLFLOW_TRACKING_URI, MLFLOW_REGISTRY_URI

# 1. Inicializar (toma las variables de entorno automáticamente)
manager = MLflowManager()

# 2. Entrenar
X_train = pd.DataFrame({"f1": range(100), "f2": range(100, 200)})
y_train = pd.Series([0] * 50 + [1] * 50)
model = GradientBoostingClassifier(n_estimators=100).fit(X_train, y_train)

# 3. Registrar con nombre de modelo de tres niveles
manager.start_run(experiment_name="/Users/user@company.com/classification")
manager.log_params({"n_estimators": 100, "model_type": "GradientBoosting"})
manager.log_metrics({
    "accuracy": accuracy_score(y_train, model.predict(X_train)),
    "f1": f1_score(y_train, model.predict(X_train)),
})

version = manager.log_model(
    model,
    artifact_path="model",
    flavor="sklearn",
    registered_model_name="prod_catalog.ml_schema.classifier_v1",
    alias="challenger",
    input_example=X_train.head(1),
)
manager.end_run()

# 4. Promover si es mejor que el champion
result = manager.compare_models(
    "prod_catalog.ml_schema.classifier_v1",
    metric="f1",
    higher_is_better=True,
)
if result.should_promote:
    manager.promote(
        "prod_catalog.ml_schema.classifier_v1",
        from_alias="challenger",
        to_alias="champion",
    )

# 5. Cargar champion para inferencia
loaded_model, metadata = manager.load_model(
    "prod_catalog.ml_schema.classifier_v1",
    alias="champion",
)
predictions = loaded_model.predict(X_train.head(5))
print(f"Versión: {metadata['model_info']['version']}, Predicciones: {predictions}")
```

## Manejo de errores

Todos los métodos traducen la propia `MlflowException` de MLflow a uno de los
tipos de excepción de `dbkmlflow` antes de que llegue a quien llama — ninguna
`MlflowException` cruza el límite público sin envolver, y el original siempre
se conserva como `__cause__`:

- `ConfigurationError` — argumentos inválidos, un nombre de modelo rechazado,
  o una etiqueta requerida ausente.
- `RunError` — una operación necesitaba un run activo y no lo había.
- `ModelNotFoundError` — el modelo, la versión o el alias realmente no
  existen.
- `RegistryError` — el registro rechazó la llamada por cualquier otro motivo
  (permisos, red, fallo del backend). Se mantiene distinto de
  `ModelNotFoundError` para que un error de permisos nunca se reporte como un
  modelo ausente.
- `ArtifactError` — falló el registro, la descarga o el guardado de
  artefactos.

Todas heredan de `DbkmlflowError`.

```python
from dbkmlflow import MLflowManager, ModelNotFoundError, ConfigurationError

manager = MLflowManager(tracking_uri="sqlite:///mlflow.db")

try:
    model, meta = manager.load_model("main.default.modelo_inexistente", alias="champion")
except ModelNotFoundError as e:
    print(f"Modelo no encontrado: {e}")
except ConfigurationError as e:
    print(f"Error de configuración: {e}")
```

## Referencia de variables de entorno

| Variable | Descripción | Ejemplo |
|---|---|---|
| `MLFLOW_TRACKING_URI` | URI del servidor de tracking de MLflow | `sqlite:///mlflow.db` o `databricks` |
| `MLFLOW_REGISTRY_URI` | URI del registro de modelos de MLflow | `databricks-uc` |
| `DATABRICKS_HOST` | URL del workspace de Databricks | `https://adb-123.12.azuredatabricks.net` |
| `DATABRICKS_TOKEN` | Token de acceso personal de Databricks | `dapi1234567890abcdef` |
| `DBKMLFLOW_REQUIRED_TAGS` | Etiquetas requeridas separadas por comas | `owner,project,team` |
| `DBKMLFLOW_DEFAULT_ALIAS` | Alias aplicado si se omite `alias=` (sin valor por defecto) | `challenger` |

## Desarrollo

```bash
pip install -e ".[dev]"
ruff check src tests
mypy src
pytest --cov=dbkmlflow --cov-report=json --cov-report=term-missing
python scripts/check_coverage.py  # exige un mínimo de 85% por archivo, no solo en total
```

Consulta `CHANGELOG.md` para ver qué cambió en cada versión (en inglés, como
el resto del código).
