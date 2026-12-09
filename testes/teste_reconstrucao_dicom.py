"""Teste rescontrução de imagens 3D (tomografia)"""

from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from modelo3d.malha import construir_malha, exportar_malha

#Carrega a máscara segmentada
mascara = np.load("saídas/mascara_torax.npy")

espacamento = tuple(np.load("saídas/espacamento_torax.npy"))

print("Máscara carregada!")
print("Dimensões:", mascara.shape)
print("Espaçamento:", espacamento)
print("Voxels segmentados:", np.count_nonzero(mascara))

#Verifica se existem objetos segmentados
if not np.any(mascara):
    raise ValueError("A máscara está vazia.")

#Inicia a reconstrução tridimensional
print("\nIniciando reconstrução 3D...")

inicio = perf_counter()

vertices, faces = construir_malha(
    volume_bool=mascara,
    espacamento=espacamento,
    nivel=0.5,
    passo=1,
    n_iter=300
)

tempo = perf_counter() - inicio

#Cria a malha para verificação
malha = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

#Exibe os resultados
print("\nReconstrução concluída!")
print("Vértice:", len(vertices))
print("Faces:", len(faces))
print("Malha fechada:", malha.is_watertight)
print("Dimensões (z, y, x):", malha.extents)
print(f"Tempo de reconstrução {tempo:2f} segundos")

#Exporta os modelos
pasta_saída = Path("saídas/torax")
pasta_saída.mkdir(parents=True, exist_ok=True)

exportar_malha(vertices, faces, pasta_saída / "torax.stl", pasta_saída / "torax.obj")

print("\nArquivos exportados com sucesso!")
print("STL:", pasta_saída / "torax.stl")
print("OBJ:", pasta_saída / "torax.obj")
