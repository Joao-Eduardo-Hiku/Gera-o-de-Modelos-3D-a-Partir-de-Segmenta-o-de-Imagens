"""Executa o pipeline completo da Fase 2 (imagem 2D -> modelo 3D) pelo terminal."""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Garante que o Python ache os outros módulos mesmo rodando este arquivo direto.
PASTA_SRC = str(Path(__file__).resolve().parents[1])
if PASTA_SRC not in sys.path:
    sys.path.insert(0, PASTA_SRC)

from modelo3d.integracao_blender import abrir_blender
from modelo3d.leitura_coco import (
    ARQUIVO_ANOTACOES_PADRAO,
    PASTA_IMAGENS_PADRAO,
    carregar_instancia_coco,
)
from modelo3d.malha import construir_malha, exportar_malha
from modelo3d.metricas_segmentacao import dice, iou, iou_da_projecao
from modelo3d.ponte_octave import iniciar_octave
from modelo3d.pseudovolume import mascara_para_volume


# Abre uma foto comum (JPEG ou PNG) do computador e converte para RGB.
def carregar_imagem_de_arquivo(caminho_imagem):
    foto_bgr = cv2.imread(caminho_imagem)
    if foto_bgr is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {caminho_imagem}")

    return cv2.cvtColor(foto_bgr, cv2.COLOR_BGR2RGB)


# Chama a segmentação 2D no Octave e garante que o Octave seja fechado no final.
def segmentar_no_octave(imagem, sigma):
    octave = iniciar_octave()
    try:
        mascara = octave.segmentar_imagem(imagem, float(sigma))
    finally:
        octave.exit()

    return np.asarray(mascara, dtype=bool)


# Mostra no terminal um resumo organizado com os arquivos gerados e as notas.
def mostrar_resumo(resultados):
    print("\n--- Resumo da execução ---")
    print("STL salvo em:", resultados["caminho_stl"])
    print("OBJ salvo em:", resultados["caminho_obj"])
    print("Tempo total (segundos):", round(resultados["tempo_segundos"], 2))
    print("IoU da projeção 3D -> 2D:", round(resultados["iou_projecao"], 4))

    if resultados["dice"] is not None:
        print("Dice (contra o COCO):", round(resultados["dice"], 4))
        print("IoU  (contra o COCO):", round(resultados["iou"], 4))


# Junta todas as etapas da Fase 2: leitura, segmentação, pseudovolume, malha e métricas.
def executar_pipeline_imagem(
    caminho_imagem=None,
    id_coco=None,
    modo="extrusao",
    sigma=1.0,
    pasta_saida="saidas",
    espessura=20,
    fator_altura=1.0,
    n_iter=300,
    blender=True,
    pasta_imagens=PASTA_IMAGENS_PADRAO,
    arquivo_anotacoes=ARQUIVO_ANOTACOES_PADRAO,
):
    if caminho_imagem is None and id_coco is None:
        raise ValueError("Informe --imagem ou --id-coco para executar.")
    if caminho_imagem is not None and id_coco is not None:
        raise ValueError("Informe apenas um deles: --imagem ou --id-coco.")

    inicio = time.time()
    mascara_referencia = None

    if id_coco is not None:
        imagem, mascara_referencia = carregar_instancia_coco(
            pasta_imagens, arquivo_anotacoes, id_coco
        )
        nome_base = f"coco_{id_coco}_{modo}"
    else:
        imagem = carregar_imagem_de_arquivo(caminho_imagem)
        nome_arquivo = Path(caminho_imagem).stem
        nome_base = f"{nome_arquivo}_{modo}"

    mascara_obtida = segmentar_no_octave(imagem, sigma)
    volume_bool, espacamento = mascara_para_volume(
        mascara_obtida,
        modo=modo,
        espessura=espessura,
        fator_altura=fator_altura,
    )

    vertices, faces = construir_malha(
        volume_bool,
        espacamento,
        nivel=0.5,
        passo=1,
        n_iter=n_iter,
    )

    os.makedirs(pasta_saida, exist_ok=True)
    caminho_stl = os.path.join(pasta_saida, f"{nome_base}.stl")
    caminho_obj = os.path.join(pasta_saida, f"{nome_base}.obj")
    exportar_malha(vertices, faces, caminho_stl, caminho_obj)

    nota_projecao = iou_da_projecao(
        vertices, faces, mascara_obtida, espacamento=espacamento
    )

    nota_dice = None
    nota_iou = None
    if mascara_referencia is not None:
        nota_dice = dice(mascara_obtida, mascara_referencia)
        nota_iou = iou(mascara_obtida, mascara_referencia)

    resultados = {
        "caminho_stl": caminho_stl,
        "caminho_obj": caminho_obj,
        "dice": nota_dice,
        "iou": nota_iou,
        "iou_projecao": nota_projecao,
        "tempo_segundos": time.time() - inicio,
    }
    mostrar_resumo(resultados)

    if blender:
        try:
            abrir_blender(caminho_stl, modo="imagem")
        except (OSError, ValueError) as erro:
            print("Não foi possível abrir o Blender automaticamente:", erro)

    return resultados


# Lê as opções que o usuário digitou no terminal.
def ler_argumentos_da_linha_de_comando():
    leitor = argparse.ArgumentParser(
        description="Gera um modelo 3D (STL e OBJ) a partir de uma imagem 2D."
    )
    leitor.add_argument("--imagem", help="Caminho de uma foto comum (JPEG ou PNG).")
    leitor.add_argument("--id-coco", type=int, help="ID de uma anotação do COCO.")
    leitor.add_argument(
        "--modo",
        choices=["extrusao", "inflacao"],
        default="extrusao",
        help="Tipo de pseudovolume (padrão: extrusao).",
    )
    leitor.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Intensidade do filtro Gaussiano (padrão: 1.0).",
    )
    leitor.add_argument(
        "--saida",
        default="saidas",
        help="Pasta onde os modelos 3D serão salvos (padrão: saidas).",
    )
    leitor.add_argument(
        "--espessura",
        type=int,
        default=20,
        help="Espessura em fatias para o modo extrusao (padrão: 20).",
    )
    leitor.add_argument(
        "--fator-altura",
        type=float,
        default=1.0,
        help="Multiplicador de altura para o modo inflacao (padrão: 1.0).",
    )
    leitor.add_argument(
        "--iteracoes",
        type=int,
        default=300,
        help="Quantidade de passos da suavização da malha (padrão: 300).",
    )
    leitor.add_argument(
        "--sem-blender",
        action="store_true",
        help="Não abre o modelo automaticamente no Blender.",
    )
    return leitor.parse_args()


def main():
    args = ler_argumentos_da_linha_de_comando()
    executar_pipeline_imagem(
        caminho_imagem=args.imagem,
        id_coco=args.id_coco,
        modo=args.modo,
        sigma=args.sigma,
        pasta_saida=args.saida,
        espessura=args.espessura,
        fator_altura=args.fator_altura,
        n_iter=args.iteracoes,
        blender=not args.sem_blender,
    )


if __name__ == "__main__":
    main()