import numpy as np
import trimesh

from modelo3d.malha import construir_malha, exportar_malha

def criar_esfera():
    """Cria um volume binario de uma esfera"""

    tamanho = 64
    raio = 20
    centro = tamanho // 2

    z, y, x = np.indices((tamanho, tamanho, tamanho))

    volume = ((x - centro) ** 2 + (y - centro) ** 2 
        + (z - centro) ** 2) <= raio ** 2

    return volume

def teste_reconstrucao():
    volume = criar_esfera()

    vertices, faces = construir_malha(
        volume,
        espacamento=(1.0, 1.0, 1.0),
        nivel=0.5,
        passo=1,
        n_iter=300
    )

    assert len(vertices) > 0
    assert len(faces) > 0

    malha = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    assert malha.is_watertight

    print("\nReconstrução concluída!")
    print("Vertices:", len(vertices))
    print("Faces:", len(faces))
    print("Malha fechada:", malha.is_watertight)

    exportar_malha(vertices, faces, "saídas/esfera_teste.stl", "saídas/esfera_teste.obj")

    print("Arquivos STL e OBJ exportados.")

if __name__ == "__main__":
    teste_reconstrucao()