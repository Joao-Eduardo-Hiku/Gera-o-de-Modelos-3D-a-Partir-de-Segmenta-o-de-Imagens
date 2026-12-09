"""Teste dimensional dos modelos do torax"""

import numpy as np
import trimesh

from modelo3d.metricas_dimensionais import(
    calcular_metricas_dimensionais,
    exibir_metricas_dimensionais,
    calcular_erro_percentual
)

#Válida a formula com os resultados do TCC

print("VALIDAÇÃO DA FORMULA DO TCC")

erro_ap = calcular_erro_percentual(183.52, 183.45)

erro_ll = calcular_erro_percentual(137.56, 137.83)

erro_medio = (erro_ap + erro_ll) / 2

print(f"Erro antero-posterior: {erro_ap:.4f}%")
print(f"Erro latero-lateral: {erro_ll:.4f}%")
print(f"Erro médio: {erro_medio:.4f}%")

assert abs(erro_medio - 0.117) < 0.001

#Carrega a máscara de referência
mascara = np.load("saídas/torax_sem_suavizacao/mascara.npy")
espacamento = np.load("saídas/torax_sem_suavizacao/espacamento.npy")

#Modelos que serão comparados

modelos = {
    "COM SUAVIZAÇÃO":
        "saídas/torax/torax.obj",

    "SEM SUAVIZAÇÃO":
        "saídas/torax_sem_suavizacao/modelo.obj"
}

#Avaliação dimensional

for nome, caminho in modelos.items():

    print("\nMODELO:", nome)

    malha = trimesh.load(
        caminho,
        force="mesh",
        process=False
    )

    resultados = calcular_metricas_dimensionais(
        mascara,
        espacamento,
        malha.vertices
    )

    exibir_metricas_dimensionais(resultados)