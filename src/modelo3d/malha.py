"""Marching Cubes, suavizacao e exportacao. Escrita em conjunto no dia 1; dono depois: A."""

from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes
from trimesh.smoothing import filter_laplacian

def construir_malha(volume_bool, espacamento, nivel=0.5, passo=1, n_iter=300):
    """Retorna (vertices, faces) já suavizados."""

    #Conversão do volume para matriz numérica
    volume = np.asarray(volume_bool, dtype=np.float32)

    #Validação do volume
    if volume.ndim != 3:
        raise ValueError("O volume deve ser tridimensional.")

    if not np.any(volume):
        raise ValueError("O volume não possui objetos segmentados.")

    #Adiciona uma camada de zeros nas bordas
    volume = np.pad(volume, 1, mode="constant", constant_values=0)

    #Reconstrução tridimensional
    vertices, faces, normais, valores = marching_cubes(
        volume, level=nivel, spacing=espacamento,
        step_size=passo, allow_degenerate=False
    )

    #Compensa o deslocamento causado pelo padding
    vertices -= np.asarray(espacamento)

    #Cria a malha tridimensional
    malha = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)

    malha.fix_normals()

    #Suavização laplaciana
    if n_iter > 0:
        filter_laplacian(malha, lamb=0.5, iterations=n_iter, volume_constraint=True)

    #Retorna os vértices e as faces
    return np.asarray(malha.vertices), np.asarray(malha.faces)


def exportar_malha(vertices, faces, caminho_stl, caminho_obj=None):
    """Exporta a malha nos formatos STL e OBJ."""

    malha = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    #Exporta para STL
    caminho_stl = Path(caminho_stl)
    caminho_stl.parent.mkdir(parents=True, exist_ok=True)

    malha.export(str(caminho_stl))

    #Exportacao OBJ
    if caminho_obj is not None:
        caminho_obj = Path(caminho_obj)
        caminho_obj.parent.mkdir(parents=True, exist_ok=True)

        malha.export(str(caminho_obj))
