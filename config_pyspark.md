Paramètre	Valeur	Raison
master	local[4] (ou local[2])	limite la pression mémoire
spark.driver.memory	3g	laisse ~5 Go à l'OS, à l'IDE et au navigateur
spark.sql.shuffle.partitions	16	la valeur par défaut (200) est absurde pour 1M de lignes
spark.sql.adaptive.enabled	true	fusionne les petites partitions
spark.ui.enabled	false	économise de la mémoire (réactivable)