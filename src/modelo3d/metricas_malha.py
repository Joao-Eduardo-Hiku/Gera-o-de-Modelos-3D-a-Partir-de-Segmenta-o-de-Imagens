"""Métricas de qualidade de malhas tridimensionais"""

import numpy as np
import trimesh

def calcular_metricas_malha(vertices, faces, tempo_execucao=None):
    #Calcula métricas geometricas e topologicas

    vertices = np.asarray(vertices)
    faces = np.asarray(faces)

    #Validação dos dados
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Vértices inválidos.")

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Faces inválidas.")

    #Criação da malha sem modificar sua geometria
    malha = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    #Quantidade de vértices e faces
    quantidade_vertices = len(malha.vertices)
    quantidade_faces = len(malha.faces)

    #Verificação da topologia
    fechada = bool(malha.is_watertight)
    orientacao_consistente = bool(malha.is_winding_consistent)

    #Contagem das ocorrências das arestas
    contagem_arestas = np.bincount(malha.edges_unique_inverse)

    #Arestas pertencentes a apenas uma face
    arestas_fronteira = int(np.count_nonzero(contagem_arestas == 1))

    #Arestas compartilhadas por mais de duas faces
    arestas_nao_manifold = int(np.count_nonzero(contagem_arestas > 2))

    #Componentes conectados por arestas
    componentes = trimesh.graph.connected_components(malha.face_adjacency, nodes=np.arange(len(malha.faces)), min_len=1)

    quantidade_componentes = len(componentes)

    #Métricas geométricas
    area = float(malha.area)

    dimensoes = malha.extents.tolist()

    #O volume somente será informado quando válido
    volume = None

    if malha.is_volume:
        volume = float(malha.volume)

    #Organiza os resultados
    metricas = {
        "vertices": quantidade_vertices,
        "faces": quantidade_faces,
        "watertight": fechada,
        "orientacao_consistente": orientacao_consistente,
        "arestas_fronteira": arestas_fronteira,
        "arestas_nao_manifold": arestas_nao_manifold,
        "componentes_conexos": quantidade_componentes,
        "area_superficial": area,
        "volume_geometrico": volume,
        "dimensoes": dimensoes,
        "tempo_execucao": tempo_execucao
    }

    return metricas

def exibir_metricas(metricas):
    #Exibe as métricas no terminal

    print("\n" + "=" * 50)
    print("MÉTRICAS DA MALHA")
    print("=" * 50)

    for nome, valor in metricas.items():
        if valor is None:
            print(f"{nome}: Não disponível")

        elif isinstance(valor, float):
            print(f"{nome}: {valor:.4f}")
        
        else:
            print(f"{nome}: {valor}")