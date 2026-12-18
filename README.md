# Numerai-Quant

Predicciones de Numerai Classic v6.0 en GitHub Actions. Entrenamiento independiente en Colab. El código, los registros de ejecución y los archivos del repositorio son públicos.

## Primera prueba

1. Usa un repositorio público con rama principal main. Incluye .github/workflows/numerai.yml, daily.py, requirements.txt, test_daily.py, .gitignore y README.md en sus rutas originales. Si el explorador omite .github, crea el archivo desde Add file → Create new file con la ruta completa.
2. Abre Actions → Numerai Classic → Run workflow. Sin model.enc se ejecutan solo las pruebas sintéticas. No requieren credenciales.
3. Entrena en Colab. Exporta el Booster LightGBM como texto UTF-8 cifrado con Fernet. Publica solo model.enc en la raíz. En Settings → Secrets and variables → Actions → Secrets agrega MODEL_KEY con el contenido de la clave privada de Fernet. No subas la clave, el notebook ejecutado, los datos ni el modelo original.
4. Repite Run workflow cuando haya datos live disponibles. Comprueba que aparezca el número de predicciones verificadas. Las ejecuciones manuales nunca envían predicciones.

## Operación opcional

Usa un modelo Classic dedicado, sin otra automatización. En Secrets agrega NUMERAI_PUBLIC_ID, NUMERAI_SECRET_KEY y NUMERAI_MODEL_ID (UUID del modelo). Usa credenciales con los permisos mínimos para consultar modelos y envíos y subir predicciones, sin permisos de staking. Protege main y revisa cambios en código, dependencias y workflows antes de integrarlos. Nunca pegues secretos en el código, issues o registros.

Para activar, en la pestaña Variables crea ENABLE_SUBMISSIONS con valor true. Para detener, cambia el valor a false y cancela ejecuciones pendientes. No modifica el staking. Si hay NMR comprometido, los envíos sí pueden afectar los resultados económicos.

Martes a sábado a las 12:07, 12:22 y 12:42 UTC. GitHub puede retrasar u omitir ejecuciones. Se verifica la ventana de la ronda y se conserva cualquier envío ya seleccionado. Una respuesta de recepción no garantiza la selección. Revisa el panel de Numerai y activa las notificaciones de fallos de Actions. Si se retrasa la apertura más allá del último intento, puede faltar el envío. Comprueba periódicamente que siga activo el cron.

Para actualizar, vuelve a entrenar y cifra con la misma MODEL_KEY antes de sustituir model.enc. Si la clave se filtra, considera expuestas las versiones anteriores y rota la clave. No reutilices claves de Numerai para cifrar.

## Prueba local

Python 3.12 en Linux. Ejecuta python -m pip install -r requirements.txt y luego python -m unittest -v. Con MODEL_KEY y model.enc, python daily.py simula la ronda. El argumento --send activa envíos reales.

[Documentación de Numerai](https://docs.numer.ai/numerai-tournament/submissions)
