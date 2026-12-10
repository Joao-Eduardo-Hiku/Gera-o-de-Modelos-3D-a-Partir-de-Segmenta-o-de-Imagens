"""Pipeline de reconstrução 3D de imagens DICOM"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from modelo3d.leitura_dicom import carregar_serie_dicom
from modelo3d.ponte_octave import iniciar_octave
from modelo3d.malha import construir_malha, exportar_malha

import json

from modelo3d.metricas_malha import (
    calcular_metricas_malha,
    exibir_metricas
)

from modelo3d.metricas_dimensionais import (
    calcular_metricas_dimensionais,
    exibir_metricas_dimensionais
)

from modelo3d.integracao_blender import abrir_blender

def executar_dicom(pasta, 
                   sigma=1.0, 
                   limiar=300.0, 
                   n_iter=300,
                   saida="saidas/torax", 
                   blender=False):
    
    inicio_total = perf_counter()

    pasta_saida = Path(saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("RECONSTRUÇÃO 3D - MODO DICOM")
    print("=" * 50)

    print("Pasta DICOM:", pasta)
    print("Sigma:", sigma)
    print("Limiar:", limiar, "HU")
    print("Iterações:", n_iter)
    print("Pasta de saída", pasta_saida)

    #Leitura da série DICOM
    print("\n[1/6] Carregando imagens DICOM...")

    inicio = perf_counter()

    volume, espacamento = carregar_serie_dicom(pasta)
    
    tempo_leitura = perf_counter() - inicio

    print("Dimensões:", volume.shape)
    print("Espaçamento:", espacamento)
    print("Menor HU:", volume.min())
    print("Maior HU:", volume.max())
    print(f"Tempo: {tempo_leitura:.2f} s")

    #Segmentação tridimensional
    print("\n[2/6] Segmentando volume...")

    inicio = perf_counter()
    oc = iniciar_octave()

    try:
        mascara = oc.feval("segmentar_volume", volume, float(sigma), float(limiar), nout=1)

    finally:
        oc.exit()

    mascara = np.asarray(mascara, dtype=bool)

    if mascara.shape != volume.shape:
        raise ValueError("A máscara possui dimensões incorretas.")

    voxels = int(np.count_nonzero(mascara))

    if voxels == 0:
        raise ValueError("Nnehum objeto foi encontrado na segmentação.")

    tempo_segmentacao = perf_counter() - inicio

    print("Voxels segmentados:", voxels)
    print(f"Tempo: {tempo_segmentacao:.2f} s")

    #Salva os resultados intermediarios
    np.save(pasta_saida / "mascara.npy", mascara)
    np.save(pasta_saida / "espacamento.npy", espacamento)

    #Reconstrução tridimensional
    print("\n[3/6] Construindo malha 3D...")

    inicio = perf_counter()

    vertices, faces = construir_malha(volume_bool=mascara,
                                      espacamento=espacamento,
                                      nivel=0.5,
                                      passo=1,
                                      n_iter=n_iter)

    tempo_reconstrucao = perf_counter() - inicio

    print("Vértices:", len(vertices))
    print("Faces:", len(faces))
    print(f"Tempo: {tempo_reconstrucao:.2f} s")

    #Cria objeto para verificação da malha
    malha = trimesh.Trimesh(vertices=vertices,faces=faces,process=False)

    #Exportação
    print("\n[4/6] Exportando modelos...")

    inicio = perf_counter()

    caminho_stl = pasta_saida / "modelo.stl"
    caminho_obj = pasta_saida / "modelo.obj"

    exportar_malha(vertices, faces, caminho_stl, caminho_obj)

    tempo_exportacao = perf_counter() - inicio

    #Calculo das metricas
    print("\n[5/6] Calculando métricas...")

    inicio = perf_counter()

    metricas_malha = calcular_metricas_malha(vertices, faces, tempo_execucao=tempo_reconstrucao)

    metricas_dimensionais = calcular_metricas_dimensionais(
        mascara,
        espacamento,
        vertices
    )

    exibir_metricas(metricas_malha)

    exibir_metricas_dimensionais(metricas_dimensionais)

    tempo_metricas = perf_counter() - inicio
    
    tempo_total = perf_counter() - inicio_total

    #Organiza os resultados da execução
    resultados = {
        "pasta_dicom": str(pasta),

        "parametros": {
            "sigma": float(sigma),
            "limiar": float(limiar),
            "n_iter": int(n_iter)
        },

        "volume_original": {
            "dimensoes": list(volume.shape),
            "espacamento": list(map(float, espacamento)),
            "menor_hu": float(volume.min()),
            "maior_hu": float(volume.max()),
            "voxels_totais": int(volume.size),
            "voxels_segmentados": voxels
        },

        "metricas_malha": metricas_malha,

        "metricas_dimensionais": metricas_dimensionais,

        "tempos": {
            "leitura": tempo_leitura,
            "segmentacao": tempo_segmentacao,
            "reconstrucao": tempo_reconstrucao,
            "exportacao": tempo_exportacao,
            "metricas": tempo_metricas,
            "total": tempo_total
        },

        "arquivos": {
            "stl": str(caminho_stl),
            "obj": str(caminho_obj)
        }
    }

    #Salvamento dos resultados
    print("\n[6/6] Salvando resultados...")

    caminho_json = pasta_saida / "metricas.json"

    with open(
        caminho_json,
        "w",
        encoding="utf-8"
    ) as arquivo:

        json.dump(
            resultados,
            arquivo,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 50)
    print("PROCESSAMENTO CONCLUÍDO")
    print("=" * 50)

    print("Vértices:", len(vertices))
    print("Faces:", len(faces))
    print("Malha fechada:", malha.is_watertight)

    print(
        f"Erro dimensional médio 3D: "
        f"{metricas_dimensionais['erro_medio_3d']:.4f}%"
    )

    print(f"Tempo total: {tempo_total:.2f} segundos")

    print("\nArquivos gerados:")
    print("STL:", caminho_stl)
    print("OBJ:", caminho_obj)
    print("JSON:", caminho_json)

    # Abertura automática opcional
    if blender:

        print("\nAbrindo Blender...")

        try:
            abrir_blender(
                caminho_stl,
                modo="dicom"
            )

        except (OSError, ValueError) as erro:
            print("Não foi possível abrir o Blender.")
            print("Motivo:", erro)

    return resultados


def main():

    parser = argparse.ArgumentParser(
        description="Reconstrução 3D de imagens DICOM"
    )

    parser.add_argument(
        "--pasta",
        required=True,
        help="Pasta contendo a série DICOM"
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Sigma do filtro Gaussiano"
    )

    parser.add_argument(
        "--limiar",
        type=float,
        default=300.0,
        help="Limiar de segmentação em HU"
    )

    parser.add_argument(
        "--n_iter",
        type=int,
        default=300,
        help="Número de iterações de suavização"
    )

    parser.add_argument(
        "--saida",
        default="saídas/torax",
        help="Pasta de saída dos resultados"
    )

    parser.add_argument(
        "--blender",
        action="store_true",
        help="Abre automaticamente o modelo no Blender"
    )

    args = parser.parse_args()

    if args.sigma < 0:
        parser.error("Sigma não pode ser negativo.")

    if args.n_iter < 0:
        parser.error("O número de iterações não pode ser negativo.")

    print("Iniciando pipeline DICOM...")

    executar_dicom(
        pasta=args.pasta,
        sigma=args.sigma,
        limiar=args.limiar,
        n_iter=args.n_iter,
        saida=args.saida,
        blender=args.blender
    )

if __name__ == "__main__":
    main()