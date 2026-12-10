"""Teste isolado de segmentação 2D com GrabCut, abertura morfológica e geração 3D."""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_fill_holes

PASTA_SRC = str(Path(__file__).resolve().parents[1] / "src")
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
from modelo3d.pseudovolume import mascara_para_volume


def manter_maior_componente(mascara_bool):
    mascara_u8 = mascara_bool.astype(np.uint8)
    qtd, rotulos, stats, _ = cv2.connectedComponentsWithStats(mascara_u8, connectivity=8)

    if qtd <= 1:
        return mascara_bool

    areas = stats[1:, cv2.CC_STAT_AREA]
    maior_id = 1 + int(np.argmax(areas))
    return rotulos == maior_id


def segmentar_com_grabcut(imagem_rgb, margem=12, iteracoes_gc=5, tamanho_abertura=7):
    altura, largura = imagem_rgb.shape[:2]

    mx = max(1, min(margem, largura // 8))
    my = max(1, min(margem, altura // 8))
    retangulo = (mx, my, largura - 2 * mx, altura - 2 * my)

    mascara_gc = np.zeros((altura, largura), np.uint8)
    modelo_fundo = np.zeros((1, 65), np.float64)
    modelo_frente = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        imagem_rgb,
        mascara_gc,
        retangulo,
        modelo_fundo,
        modelo_frente,
        iteracoes_gc,
        cv2.GC_INIT_WITH_RECT,
    )

    mascara = (mascara_gc == cv2.GC_FGD) | (mascara_gc == cv2.GC_PR_FGD)
    if not np.any(mascara):
        return mascara, retangulo

    mascara_u8 = mascara.astype(np.uint8)

    # Abertura morfológica: remove fiapos e hastes finas (ex.: arame da tampa) antes de fechar.
    if tamanho_abertura >= 3:
        elemento_abertura = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (tamanho_abertura, tamanho_abertura)
        )
        mascara_aberta = cv2.morphologyEx(mascara_u8, cv2.MORPH_OPEN, elemento_abertura)
        if np.any(mascara_aberta):
            mascara_u8 = mascara_aberta

    # Fechamento morfológico, preenchimento de buracos e maior componente conexo.
    elemento_fechamento = np.ones((3, 3), np.uint8)
    mascara_fechada = cv2.morphologyEx(mascara_u8, cv2.MORPH_CLOSE, elemento_fechamento)
    mascara_preenchida = binary_fill_holes(mascara_fechada > 0)
    mascara_final = manter_maior_componente(mascara_preenchida)

    return mascara_final, retangulo


def mostrar_comparacao(imagem_rgb, mascara_obtida, retangulo, gabarito=None, titulo=""):
    x, y, w, h = retangulo
    foto_com_caixa = imagem_rgb.copy()
    cv2.rectangle(foto_com_caixa, (x, y), (x + w, y + h), (0, 255, 0), 1)

    total_paineis = 3 if gabarito is not None else 2
    fig, axs = plt.subplots(1, total_paineis, figsize=(4 * total_paineis, 4))

    axs[0].imshow(foto_com_caixa)
    axs[0].set_title("Foto (caixa GrabCut)")
    axs[0].axis("off")

    if gabarito is not None:
        axs[1].imshow(gabarito, cmap="gray")
        axs[1].set_title("Gabarito COCO")
        axs[1].axis("off")
        idx_masc = 2
    else:
        idx_masc = 1

    axs[idx_masc].imshow(mascara_obtida, cmap="gray")
    axs[idx_masc].set_title("Máscara GrabCut")
    axs[idx_masc].axis("off")

    if titulo:
        fig.suptitle(titulo)

    plt.tight_layout()
    plt.show()


def main():
    leitor = argparse.ArgumentParser(description="Testa segmentação com GrabCut.")
    leitor.add_argument("--id-coco", type=int, help="ID de uma anotação do COCO.")
    leitor.add_argument("--imagem", help="Caminho de uma foto local (JPG/PNG).")
    leitor.add_argument("--margem", type=int, default=12, help="Margem da caixa inicial (padrão: 12).")
    leitor.add_argument("--iteracoes-gc", type=int, default=5, help="Iterações do GrabCut (padrão: 5).")
    leitor.add_argument(
        "--abertura",
        type=int,
        default=7,
        help="Tamanho do elemento elíptico da abertura morfológica (0 para desligar; padrão: 7).",
    )
    leitor.add_argument("--modo", choices=["extrusao", "inflacao"], default="inflacao")
    leitor.add_argument("--espessura", type=int, default=20, help="Espessura na extrusão (padrão: 20).")
    leitor.add_argument("--fator-altura", type=float, default=0.8, help="Fator de altura na inflação (padrão: 0.8).")
    leitor.add_argument("--gerar-3d", action="store_true", help="Gera STL/OBJ e abre no Blender.")
    args = leitor.parse_args()

    if args.id_coco is None and args.imagem is None:
        leitor.error("Informe --id-coco ou --imagem.")

    inicio = time.time()
    gabarito = None

    if args.id_coco is not None:
        imagem, gabarito = carregar_instancia_coco(
            PASTA_IMAGENS_PADRAO, ARQUIVO_ANOTACOES_PADRAO, args.id_coco
        )
        nome_base = f"grabcut_coco_{args.id_coco}_{args.modo}"
    else:
        foto_bgr = cv2.imread(args.imagem)
        if foto_bgr is None:
            raise FileNotFoundError(f"Não consegui abrir a imagem: {args.imagem}")
        imagem = cv2.cvtColor(foto_bgr, cv2.COLOR_BGR2RGB)
        nome_base = f"grabcut_{Path(args.imagem).stem}_{args.modo}"

    mascara_obtida, retangulo = segmentar_com_grabcut(
        imagem,
        margem=args.margem,
        iteracoes_gc=args.iteracoes_gc,
        tamanho_abertura=args.abertura,
    )
    tempo_seg = time.time() - inicio

    print(f"\n--- Teste GrabCut ({nome_base}) ---")
    print(f"Tempo de segmentação: {tempo_seg:.2f} s")

    titulo = nome_base
    if gabarito is not None:
        nota_dice = dice(mascara_obtida, gabarito)
        nota_iou = iou(mascara_obtida, gabarito)
        print(f"Dice (contra o COCO): {nota_dice:.4f}")
        print(f"IoU  (contra o COCO): {nota_iou:.4f}")
        titulo = f"ID {args.id_coco} | Dice={nota_dice:.3f} | IoU={nota_iou:.3f}"

    if args.gerar_3d:
        volume_bool, espacamento = mascara_para_volume(
            mascara_obtida,
            modo=args.modo,
            espessura=args.espessura,
            fator_altura=args.fator_altura,
        )
        vertices, faces = construir_malha(volume_bool, espacamento, nivel=0.5, passo=1, n_iter=300)

        pasta_saida = "saidas/teste_grabcut"
        os.makedirs(pasta_saida, exist_ok=True)
        caminho_stl = os.path.join(pasta_saida, f"{nome_base}.stl")
        caminho_obj = os.path.join(pasta_saida, f"{nome_base}.obj")
        exportar_malha(vertices, faces, caminho_stl, caminho_obj)

        nota_proj = iou_da_projecao(vertices, faces, mascara_obtida, espacamento=espacamento)
        print(f"IoU da projeção 3D -> 2D: {nota_proj:.4f}")
        print("STL salvo em:", caminho_stl)

        try:
            abrir_blender(caminho_stl, modo="imagem")
        except (OSError, ValueError) as erro:
            print("Não foi possível abrir o Blender:", erro)

    mostrar_comparacao(imagem, mascara_obtida, retangulo, gabarito=gabarito, titulo=titulo)


if __name__ == "__main__":
    main()