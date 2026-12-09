"""Compara as métricas dos modelos do torax"""

import trimesh

from modelo3d.metricas_malha import(calcular_metricas_malha, exibir_metricas)

modelos = {
    "COM SUAVIZAÇÃO":
        "saídas/torax/torax.obj",

    "SEM SUAVIZAÇÃO":
        "saídas/torax_sem_suavizacao/modelo.obj"
}

for nome, caminho in modelos.items():
    print("\nMODELO:", nome)

    malha = trimesh.load(caminho,force="mesh", process=False)

    metricas = calcular_metricas_malha(malha.vertices, malha.faces)
    exibir_metricas(metricas)