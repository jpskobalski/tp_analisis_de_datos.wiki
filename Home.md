Acá ponemos que hizo cada uno


# Maxi


# Luis


# Ronald


# Juan

## 1. Limpieza profunda de la variable de letalidad (`best_est_cleaned`)

La variable original `best`, que representa la mejor estimación del número de muertes por evento, presenta múltiples inconsistencias que deben corregirse antes de cualquier análisis o modelado. Entre los problemas detectados se encuentran:

- **Límites invertidos**: en algunos casos, `high < low`, lo cual viola la lógica de estimaciones mínima y máxima.
- **Ceros falsos**: existen eventos donde `best = 0` a pesar de que `low` o `high` indican valores positivos.
- **Datos incompletos**: frecuentemente falta alguno de los tres valores (`low`, `best`, `high`), y solo uno está disponible.
- **Distribución extremadamente asimétrica**, con una cola derecha muy pesada.

### Proceso aplicado

Para obtener una estimación robusta y consistente de la letalidad de cada evento, se implementó un proceso de limpieza en varias etapas:

1. **Corrección de inversiones**
   - Si `high < low`, los valores se intercambian.

2. **Imputación consistente**
   - Si falta `best` y existen `low` y `high`: se usa el **promedio**.
   - Si solo existe uno de los dos, se utiliza ese valor.

3. **Corrección de ceros falsos**
   - Si `best = 0` pero `low > 0` o `high > 0`, se reemplaza por el **mayor** de ambos valores.

4. **Clampeo final**
   - Se asegura la relación lógica:  
     **low ≤ best_est_cleaned ≤ high**

### Resultado

El proceso culmina en la creación de la variable:

> **`best_est_cleaned`**  
> una estimación continua, consistente y sin anomalías estructurales, apta para análisis estadístico y como base para la variable objetivo del modelo.

## 2. Análisis y tratamiento de outliers en la letalidad

La distribución de `best_est_cleaned` mostró una **cola derecha extremadamente pesada**, típica de fenómenos violentos donde unos pocos eventos concentran un número muy alto de víctimas.

### Problemas encontrados

- El método tradicional **IQR lineal** produce límites poco útiles:
  - Q3 = 5  
  - Límite superior = 11  
  ⇒ Esto considera casi cualquier evento moderadamente violento como *outlier*.

- Esto hubiera eliminado injustificadamente una gran cantidad de eventos relevantes.

### Solución adoptada: IQR en log-escala

Para capturar la estructura real de la distribución sin penalizar eventos moderados/altos:

- Se aplicó `log1p(best_est_cleaned)`  
- Se calcularon Q1, Q3 e IQR sobre esa escala  
- Los límites se reconvirtieron a la escala original mediante `expm1`

Este método genera umbrales **mucho más realistas**, manteniendo eventos genuinamente relevantes y filtrando solo casos extremadamente atípicos.

### Validación del método

Las métricas y gráficos confirmaron:

- **Reducción drástica de la curtosis**, indicando una distribución menos sesgada.
- **Boxplot más interpretable**, sin cola extrema desproporcionada.
- **Histogramas antes/después**, mostrando una distribución mucho más estable.

## 3. Construcción de la variable objetivo: `lethality_class`

Luego de obtener `best_est_cleaned`, se definieron tres categorías de letalidad para formular un problema de **clasificación multiclase**:

| **Clase** | **Rango (muertes)** | **Interpretación**           |
|-----------|----------------------|------------------------------|
| **Baja**  | 0 – 5                | Violencia localizada         |
| **Media** | 6 – 20               | Ataques moderados            |
| **Alta**  | > 20                 | Eventos masivos / intensos   |

La variable categórica resultante se denominó:

> **`lethality_class`**

y se generó mediante `pd.cut()` o `pd.qcut()`.

### Validación de la variable objetivo

El gráfico `countplot` mostró:

- Leve predominancia de la clase **baja**.
- Balance razonable entre las tres categorías.
- Clases suficientemente diferenciadas para un modelo supervisado.

Esto confirma que `lethality_class` es adecuada como **variable objetivo** para el futuro modelo de clasificación.