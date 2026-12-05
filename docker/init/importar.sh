#!/bin/bash
# MariaDB lo corre una sola vez, cuando el volumen de datos está vacío:
# importa el respaldo de docker/respaldo/ y crea el usuario de solo lectura.
archivo=$(ls /respaldo/*.sql.gz 2>/dev/null | head -1)
if [ -z "$archivo" ]; then
    echo "[ERROR] No hay ningún celeste_ml_*.sql.gz en docker/respaldo/. Cópialo ahí y vuelve a crear el contenedor."
    exit 1
fi
echo "Importando $archivo; con la base completa puede tardar más de media hora..."
zcat "$archivo" | mariadb -uroot celeste_ml
mariadb -uroot -e "CREATE USER IF NOT EXISTS 'ml_lector'@'%'; GRANT SELECT ON celeste_ml.* TO 'ml_lector'@'%'; FLUSH PRIVILEGES;"
echo "Base celeste_ml lista, con el usuario ml_lector de solo lectura."
