# Pronóstico de demanda e inventarios del Grupo 4

Abra resultados/Simulador_Grupo4.html en un navegador. Funciona sin conexión. Seleccione un código o el caso de la imagen e ingrese cualquier stock entero no negativo. Los costos se pueden modificar y se expresan en soles por unidad sobrante o faltante durante un período de reposición.

## Reentrenamiento

Probado con Python 3.12 en Linux x86-64. Desde esta carpeta ejecute:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python modelo.py "Ventas sep24 sep25 alumnos.xlsx" --salida resultados
```

Coloque junto al script el Excel original entregado en clase o use su ruta absoluta. En Windows active el entorno con .venv\Scripts\activate y ejecute el comando python sin el prefijo OPENBLAS_NUM_THREADS=1. Si la distribución xgboost-cpu no ofrece una rueda para su plataforma, instale xgboost de la misma versión. El programa vuelve a identificar los productos del grupo y toma la última fecha de la hoja Data como cierre. Conserve los códigos como texto en el Excel.

## Archivos

- validacion.csv contiene seis orígenes y 14 días por origen y producto. Real vacío representa un dato desconocido. 
- pronostico.csv contiene los siguientes 14 días con las estimaciones de los cuatro métodos. Importe SKU como texto para conservar ceros iniciales.
- datos.json contiene resultados sin redondear, errores de validación, método elegido y fechas de corte.
- Simulador_Grupo4.html incorpora los datos calculados y los escenarios de inventario. Se regenera con cada entrenamiento.
- plantilla.html implementa la interfaz y la optimización. modelo.py implementa la extracción, el entrenamiento y la evaluación.

## Interpretación

La selección usa WAPE global de validación entre los dos métodos ML. Las otras dos referencias permiten juzgar su ventaja frente a métodos simples. El signo del BIAS se calcula como pronóstico menos real. La prueba representa seis bloques sucesivos con actualización de entradas y parámetros fijos. Se usaría un segundo período futuro para verificar la selección de manera independiente.

El simulador minimiza el costo total relevante de exceso y faltante en un horizonte de protección. La referencia sin SS se calcula redondeando hacia arriba la media de los escenarios. Los costos, la distribución de los plazos y la independencia de los errores son supuestos ilustrativos. La empresa debe medir costos, faltantes y plazos antes de aplicar los resultados. El programa usa ventas como aproximación a la demanda. El ejemplo de la imagen usa sus parámetros diarios y el simulador permite contrastar 350, 450, 488, 528 y 627 unidades.
