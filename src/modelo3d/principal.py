"""Ponto de entrada único do projeto: escolhe entre o modo DICOM e o modo imagem."""

import argparse
import sys
from pathlib import Path

PASTA_SRC = str(Path(__file__).resolve().parents[1])
if PASTA_SRC not in sys.path:
    sys.path.insert(0, PASTA_SRC)

from modelo3d.executar_dicom import executar_dicom
from modelo3d.executar_imagem import executar_pipeline_imagem


# Define as opções aceitas quando o usuário escolher o modo 'dicom'.
def configurar_modo_dicom(subcomandos):
    modo_dicom = subcomandos.add_parser(
        "dicom",
        help="Gera um modelo 3D a partir de uma pasta com exames DICOM.",
    )
    modo_dicom.add_argument(
        "--pasta",
        required=True,
        help="Pasta contendo os arquivos DICOM.",
    )
    modo_dicom.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Intensidade do filtro Gaussiano (padrão: 1.0).",
    )
    modo_dicom.add_argument(
        "--limiar",
        type=float,
        default=300.0,
        help="Valor de corte em HU para separar o tecido (padrão: 300.0).",
    )
    modo_dicom.add_argument(
        "--iteracoes",
        type=int,
        default=300,
        help="Passos de suavização da malha (padrão: 300).",
    )
    modo_dicom.add_argument(
        "--saida",
        default="saidas/dicom",
        help="Pasta onde os resultados serão salvos (padrão: saidas/dicom).",
    )
    modo_dicom.add_argument(
        "--blender",
        action="store_true",
        help="Abre o modelo automaticamente no Blender no final.",
    )


# Define as opções aceitas quando o usuário escolher o modo 'imagem'.
def configurar_modo_imagem(subcomandos):
    modo_imagem = subcomandos.add_parser(
        "imagem",
        help="Gera um modelo 3D a partir de uma foto comum ou de um ID do COCO.",
    )
    modo_imagem.add_argument(
        "--imagem",
        help="Caminho de uma foto comum (JPEG ou PNG).",
    )
    modo_imagem.add_argument(
        "--id-coco",
        type=int,
        help="ID de uma anotação do COCO.",
    )
    modo_imagem.add_argument(
        "--modo",
        choices=["extrusao", "inflacao"],
        default="extrusao",
        help="Tipo de volume 3D gerado (padrão: extrusao).",
    )
    modo_imagem.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Intensidade do filtro Gaussiano (padrão: 1.0).",
    )
    modo_imagem.add_argument(
        "--espessura",
        type=int,
        default=20,
        help="Espessura em fatias no modo extrusão (padrão: 20).",
    )
    modo_imagem.add_argument(
        "--fator-altura",
        type=float,
        default=1.0,
        help="Multiplicador de altura no modo inflação (padrão: 1.0).",
    )
    modo_imagem.add_argument(
        "--iteracoes",
        type=int,
        default=300,
        help="Passos de suavização da malha (padrão: 300).",
    )
    modo_imagem.add_argument(
        "--saida",
        default="saidas/imagem",
        help="Pasta onde os resultados serão salvos (padrão: saidas/imagem).",
    )


# Lê o comando e as opções que o usuário digitou no terminal.
def ler_argumentos():
    leitor = argparse.ArgumentParser(
        description="Geração de Modelos 3D a partir de exames DICOM ou imagens comuns."
    )
    subcomandos = leitor.add_subparsers(
        dest="tipo_entrada",
        required=True,
        help="Escolha 'dicom' ou 'imagem'.",
    )
    configurar_modo_dicom(subcomandos)
    configurar_modo_imagem(subcomandos)
    return leitor.parse_args()


# Direciona a execução para o arquivo certo de acordo com o modo escolhido.
def main():
    args = ler_argumentos()

    if args.tipo_entrada == "dicom":
        executar_dicom(
            pasta=args.pasta,
            sigma=args.sigma,
            limiar=args.limiar,
            n_iter=args.iteracoes,
            saida=args.saida,
            blender=args.blender,
        )
    elif args.tipo_entrada == "imagem":
        executar_pipeline_imagem(
            caminho_imagem=args.imagem,
            id_coco=args.id_coco,
            modo=args.modo,
            sigma=args.sigma,
            pasta_saida=args.saida,
            espessura=args.espessura,
            fator_altura=args.fator_altura,
            n_iter=args.iteracoes,
        )


if __name__ == "__main__":
    main()