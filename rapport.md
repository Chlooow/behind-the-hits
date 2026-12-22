Bronze écrit, mais 1 673 lignes corrompues à comprendre
1. Verdict sur le nombre de lignes

Ton comptage manuel donne 1 159 765, Spark en lit 1 159 764. L'écart de 1 est l'en-tête, ce qui est cohérent : 1 159 764 lignes de données. L'exigence du million de lignes est satisfaite, avec une marge de 16 %. Il faudra le citer tel quel dans le rapport.


1. Bilan Bronze
Contrôle	Résultat
Lignes de données	1 159 764 (exigence du million : OK)
Colonnes	20 (19 données + _corrupt_record)
Lignes corrompues	0
Valeurs manquantes	0 sur les 19 colonnes
Taille brute	175,8 Mo (le critère « 1 Go » n'est pas atteint, on s'appuie donc sur le nombre de lignes)

Attention : 0 null ne veut pas dire « données propres ». Ce dataset peut contenir des valeurs aberrantes ou des placeholders (par exemple tempo = 0, year = 0, duration_ms extrême), ainsi que des doublons. Rien de tout ça n'est encore vérifié : c'est l'objet de l'étape suivante.