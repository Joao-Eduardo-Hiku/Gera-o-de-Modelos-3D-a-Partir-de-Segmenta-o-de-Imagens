"""Executa o pipeline da Fase 2 em várias imagens do COCO e salva um CSV."""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

PASTA_SRC = str(Path(__file__).resolve().parents[1])
if PASTA_SRC not in sys.path:
    sys.path.insert(0, PASTA_SRC)

from modelo3d.leitura_coco import (
    ARQUIVO_ANOTACOES_PADRAO,
    PASTA_IMAGENS_PADRAO,
    abrir_anotacoes,
    carregar_instancia_coco,
    escolher_anotacoes_de_objetos,
)
from modelo3d.malha import construir_malha, exportar_malha
from modelo3d.metricas_malha import calcular_metricas_malha
from modelo3d.metricas_segmentacao import dice, iou, iou_da_projecao
from modelo3d.ponte_octave import iniciar_octave
from modelo3d.pseudovolume import mascara_para_volume

COLUNAS_CSV = [
    "id_anotacao",
    "categoria",
    "modo",
    "sigma",
    "dice",
    "iou",
    "iou_projecao",
    "vertices",
    "faces",
    "watertight",
    "tempo_segundos",
    "caminho_stl",
    "caminho_obj",
    "erro",
]


# Descobre o nome da categoria do objeto (ex: bottle, cup) pelo ID da anotação.
def obter_nome_categoria(coco, id_anotacao):
    id_categoria = coco.anns[id_anotacao]["category_id"]
    return coco.cats[id_categoria]["name"]


# Gera o modelo 3D e calcula todas as notas para um modo (extrusão ou inflação).
def processar_um_modo(
    id_anotacao,
    categoria,
    mascara_obtida,
    gabarito,
    modo,
    sigma,
    espessura,
    fator_altura,
    n_iter,
    pasta_modelos,
):
    inicio = time.time()

    volume_bool, espacamento = mascara_para_volume(
        mascara_obtida,
        modo=modo,
        espessura=espessura,
        fator_altura=fator_altura,
    )

    vertices, faces = construir_malha(
        volume_bool=volume_bool,
        espacamento=espacamento,
        nivel=0.5,
        passo=1,
        n_iter=n_iter,
    )

    nome_base = f"coco_{id_anotacao}_{modo}"
    caminho_stl = os.path.join(pasta_modelos, f"{nome_base}.stl")
    caminho_obj = os.path.join(pasta_modelos, f"{nome_base}.obj")
    exportar_malha(vertices, faces, caminho_stl, caminho_obj)

    tempo_total = time.time() - inicio
    dados_malha = calcular_metricas_malha(vertices, faces, tempo_execucao=tempo_total)

    return {
        "id_anotacao": id_anotacao,
        "categoria": categoria,
        "modo": modo,
        "sigma": sigma,
        "dice": round(dice(mascara_obtida, gabarito), 4),
        "iou": round(iou(mascara_obtida, gabarito), 4),
        "iou_projecao": round(
            iou_da_projecao(vertices, faces, mascara_obtida, espacamento=espacamento),
            4,
        ),
        "vertices": dados_malha["vertices"],
        "faces": dados_malha["faces"],
        "watertight": dados_malha["watertight"],
        "tempo_segundos": round(tempo_total, 2),
        "caminho_stl": caminho_stl,
        "caminho_obj": caminho_obj,
        "erro": "",
    }


# Grava a lista de resultados em um arquivo CSV (separado por vírgulas).
def salvar_csv(linhas, caminho_csv):
    with open(caminho_csv, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS_CSV)
        escritor.writeheader()
        escritor.writerows(linhas)


# Percorre todas as imagens escolhidas do COCO e executa os modos pedidos.
def executar_lote_coco(
    quantidade=10,
    sigma=1.0,
    espessura=20,
    fator_altura=1.0,
    n_iter=300,
    modos=("extrusao", "inflacao"),
    pasta_saida="saidas/lote_coco",
    pasta_imagens=PASTA_IMAGENS_PADRAO,
    arquivo_anotacoes=ARQUIVO_ANOTACOES_PADRAO,
):
    pasta_modelos = os.path.join(pasta_saida, "modelos")
    os.makedirs(pasta_modelos, exist_ok=True)
    caminho_csv = os.path.join(pasta_saida, "metricas_lote.csv")

    ids_escolhidos = escolher_anotacoes_de_objetos(
        arquivo_anotacoes=arquivo_anotacoes,
        quantidade=quantidade,
    )
    coco = abrir_anotacoes(arquivo_anotacoes)
    linhas_resultado = []

    octave = iniciar_octave()
    try:
        total = len(ids_escolhidos)
        for indice, id_anotacao in enumerate(ids_escolhidos, start=1):
            categoria = obter_nome_categoria(coco, id_anotacao)
            print(f"\n[{indice}/{total}] Processando ID {id_anotacao} ({categoria})...")

            try:
                imagem, gabarito = carregar_instancia_coco(
                    pasta_imagens, arquivo_anotacoes, id_anotacao
                )
                mascara = octave.segmentar_imagem(imagem, float(sigma))
                mascara_bool = np.asarray(mascara, dtype=bool)
            except Exception as erro:
                print("  Erro ao preparar imagem:", erro)
                linhas_resultado.append({
                    "id_anotacao": id_anotacao,
                    "categoria": categoria,
                    "modo": "segmentacao",
                    "sigma": sigma,
                    "erro": str(erro),
                })
                continue

            for modo in modos:
                try:
                    linha = processar_um_modo(
                        id_anotacao=id_anotacao,
                        categoria=categoria,
                        mascara_obtida=mascara_bool,
                        gabarito=gabarito,
                        modo=modo,
                        sigma=sigma,
                        espessura=espessura,
                        fator_altura=fator_altura,
                        n_iter=n_iter,
                        pasta_modelos=pasta_modelos,
                    )
                    linhas_resultado.append(linha)
                    print(
                        f"  Modo {modo}: Dice={linha['dice']} | "
                        f"IoU={linha['iou']} | Proj={linha['iou_projecao']} | "
                        f"Fechada={linha['watertight']}"
                    )
                except Exception as erro:
                    print(f"  Erro no modo {modo}:", erro)
                    linhas_resultado.append({
                        "id_anotacao": id_anotacao,
                        "categoria": categoria,
                        "modo": modo,
                        "sigma": sigma,
                        "erro": str(erro),
                    })
    finally:
        octave.exit()

    salvar_csv(linhas_resultado, caminho_csv)
    print("\nLote concluído! Planilha salva em:", caminho_csv)
    return caminho_csv


# Lê as opções digitadas no terminal.
def ler_argumentos():
    leitor = argparse.ArgumentParser(
        description="Roda o pipeline em lote nas imagens do COCO e salva um CSV."
    )
    leitor.add_argument(
        "--quantidade",
        type=int,
        default=10,
        help="Quantas imagens do COCO processar (padrão: 10).",
    )
    leitor.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Valor de sigma do filtro Gaussiano (padrão: 1.0).",
    )
    leitor.add_argument(
        "--espessura",
        type=int,
        default=20,
        help="Espessura em fatias para extrusão (padrão: 20).",
    )
    leitor.add_argument(
        "--fator-altura",
        type=float,
        default=1.0,
        help="Fator de altura para inflação (padrão: 1.0).",
    )
    leitor.add_argument(
        "--iteracoes",
        type=int,
        default=300,
        help="Iterações de suavização da malha (padrão: 300).",
    )
    leitor.add_argument(
        "--saida",
        default="saidas/lote_coco",
        help="Pasta onde os modelos e o CSV serão salvos.",
    )
    return leitor.parse_args()


if __name__ == "__main__":
    args = ler_argumentos()
    executar_lote_coco(
        quantidade=args.quantidade,
        sigma=args.sigma,
        espessura=args.espessura,
        fator_altura=args.fator_altura,
        n_iter=args.iteracoes,
        pasta_saida=args.saida,
    )