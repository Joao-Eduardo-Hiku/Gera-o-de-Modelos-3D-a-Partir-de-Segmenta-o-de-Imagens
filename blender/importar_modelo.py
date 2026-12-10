"""Script executado internamente pelo Blender"""

import bpy
import sys
import math

from pathlib import Path
from mathutils import Vector

def importar_modelo(caminho, modo):

    caminho = Path(caminho)

    #Limpa a cena inicial
    bpy.ops.object.select_all(action = "SELECT")
    bpy.ops.object.delete(use_global=False)

    #Importa o arquivo
    extensao = caminho.suffix.lower()

    if extensao == ".stl":
        bpy.ops.wm.stl_import(filepath=str(caminho))

    elif extensao == ".obj":
        bpy.ops.wm.obj_import(filepath=str(caminho))

    else:
        raise ValueError("Formato não suportado.")

    #Identifica os objetos importados
    objetos = [
        obj for obj in bpy.context.selected_objects
        if obj.type == "MESH"
    ]

    if not objetos:
        raise RuntimeError("Nenhuma malha importada.")

    for objeto in objetos:
        bpy.context.view_layer.objects.active = objeto

        #Corrige a orientação do DICOM e Imagem
        if modo == "dicom":
            objeto.rotation_euler.y = math.radians(-90)
        elif modo == "imagem":
            objeto.rotation_euler.x = math.radians(-90)

        #Configura sombreamento suave
        for poligono in objeto.data.polygons:
            poligono.use_smooth = True

    bpy.context.view_layer.update()
    
    #Centraliza a visualização
    pontos = [
        objeto.matrix_world @ Vector(ponto)
        for objeto in objetos
        for ponto in objeto.bound_box
    ]

    minimo = Vector([
        min(p[i] for p in pontos)
        for i in range(3)
    ])

    maximo = Vector([
        max(p[i] for p in pontos)
        for i in range(3)
    ])

    centro = (minimo + maximo) / 2
    tamanho = (maximo - minimo).length

    for tela in bpy.data.screens:
        for area in tela.areas:
            if area.type == "VIEW_3D":
                espaco = area.spaces.active
                espaco.region_3d.view_location = centro
                espaco.region_3d.view_distance = (tamanho * 1.5)
                espaco.clip_end = max(1000, tamanho * 10)

    print("Modelo importado com sucesso!")

def main():

    argumentos = sys.argv

    if "--" not in argumentos:
        raise ValueError("Modelo não informado.")

    argumentos = argumentos[argumentos.index("--") + 1:]

    caminho = argumentos[0]

    modo = (
        argumentos[1]
        if len(argumentos) > 1
        else "dicom"    
    )

    importar_modelo(caminho, modo)

if __name__ == "__main__":
    main()