"""Leitura e seleção filtrada de objetos e animais do dataset MS COCO."""

import os
import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np
from pycocotools.coco import COCO

PASTA_IMAGENS_PADRAO = os.path.join("dados", "coco", "imagens")
ARQUIVO_ANOTACOES_PADRAO = os.path.join(
    "dados", "coco", "annotations", "instances_val2017.json"
)

CATEGORIAS_PADRAO = [
    "bottle",
    "wine glass",
    "cup",
    "bowl",
    "vase",
    "clock",
    "scissors",
    "backpack",
    "handbag",
    "suitcase",
    "umbrella",
    "book",
    "laptop",
    "cell phone",
    "sports ball",
    "fire hydrant",
    "stop sign",
]


# Carrega o arquivo JSON de anotações do COCO na memória.
def abrir_anotacoes(arquivo_anotacoes=ARQUIVO_ANOTACOES_PADRAO):
    if not os.path.isfile(arquivo_anotacoes):
        raise FileNotFoundError(
            f"Arquivo de anotações não encontrado: {arquivo_anotacoes}"
        )
    return COCO(arquivo_anotacoes)


# Garante que a foto do COCO esteja baixada localmente e devolve o caminho dela.
def garantir_imagem_local(pasta_imagens, info_imagem):
    os.makedirs(pasta_imagens, exist_ok=True)
    nome_arquivo = info_imagem["file_name"]
    caminho_local = os.path.join(pasta_imagens, nome_arquivo)

    if not os.path.isfile(caminho_local):
        url = info_imagem.get(
            "coco_url",
            f"http://images.cocodataset.org/val2017/{nome_arquivo}",
        )
        urllib.request.urlretrieve(url, caminho_local)

    return caminho_local


# Recorta a imagem e a máscara ao redor do bounding box deixando uma margem de fundo.
def recortar_com_margem(imagem_rgb, mascara_bool, bbox, margem=15):
    altura_img, largura_img = imagem_rgb.shape[:2]
    x, y, largura, altura = bbox

    x1 = max(0, int(x) - margem)
    y1 = max(0, int(y) - margem)
    x2 = min(largura_img, int(x + largura) + margem)
    y2 = min(altura_img, int(y + altura) + margem)

    return imagem_rgb[y1:y2, x1:x2], mascara_bool[y1:y2, x1:x2]


# Mede a distância euclidiana em RGB entre a cor mediana do objeto e a do fundo.
def calcular_contraste_cor(imagem_rgb, mascara_bool):
    pixels_objeto = imagem_rgb[mascara_bool].astype(float)
    pixels_fundo = imagem_rgb[~mascara_bool].astype(float)

    if len(pixels_objeto) == 0 or len(pixels_fundo) == 0:
        return 0.0

    cor_objeto = np.median(pixels_objeto, axis=0)
    cor_fundo = np.median(pixels_fundo, axis=0)
    return float(np.linalg.norm(cor_objeto - cor_fundo))


# Verifica se o objeto está inteiro dentro da foto (sem encostar nas bordas).
def objeto_esta_inteiro(anotacao, info_imagem, margem_borda=15):
    x, y, largura, altura = anotacao["bbox"]
    largura_img = info_imagem["width"]
    altura_img = info_imagem["height"]

    if x < margem_borda or y < margem_borda:
        return False
    if (x + largura) > (largura_img - margem_borda):
        return False
    if (y + altura) > (altura_img - margem_borda):
        return False

    return True


# Carrega uma instância do COCO já recortada (com margem de fundo) e seu gabarito.
def carregar_instancia_coco(
    pasta_imagens,
    arquivo_anotacoes,
    id_anotacao,
    margem_recorte=15,
):
    coco = abrir_anotacoes(arquivo_anotacoes)
    anotacao = coco.anns[id_anotacao]
    info_imagem = coco.imgs[anotacao["image_id"]]

    caminho_foto = garantir_imagem_local(pasta_imagens, info_imagem)
    foto_bgr = cv2.imread(caminho_foto)
    if foto_bgr is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {caminho_foto}")

    foto_rgb = cv2.cvtColor(foto_bgr, cv2.COLOR_BGR2RGB)
    mascara_inteira = coco.annToMask(anotacao).astype(bool)

    return recortar_com_margem(
        foto_rgb,
        mascara_inteira,
        anotacao["bbox"],
        margem=margem_recorte,
    )


# Seleciona IDs de objetos/animais inteiros, sem fragmentação e com bom contraste de cor.
def escolher_anotacoes_de_objetos(
    arquivo_anotacoes=ARQUIVO_ANOTACOES_PADRAO,
    quantidade=30,
    pasta_imagens=PASTA_IMAGENS_PADRAO,
    categorias=None,
    area_minima=8000,
    margem_borda=15,
    contraste_minimo=65.0,
    margem_recorte=15,
):
    coco = abrir_anotacoes(arquivo_anotacoes)
    lista_categorias = categorias if categorias is not None else CATEGORIAS_PADRAO
    ids_categorias = coco.getCatIds(catNms=lista_categorias)
    ids_candidatos = sorted(coco.getAnnIds(catIds=ids_categorias, iscrowd=False))

    ids_escolhidos = []
    imagens_usadas = set()

    for id_anotacao in ids_candidatos:
        if len(ids_escolhidos) >= quantidade:
            break

        anotacao = coco.anns[id_anotacao]
        id_imagem = anotacao["image_id"]

        # Evita pegar vários objetos da mesma foto.
        if id_imagem in imagens_usadas:
            continue

        # Exige área suficiente e um único polígono (indício de pouca oclusão).
        segmentacao = anotacao.get("segmentation", [])
        if anotacao["area"] < area_minima:
            continue
        if not isinstance(segmentacao, list) or len(segmentacao) != 1:
            continue

        info_imagem = coco.imgs[id_imagem]
        area_imagem = info_imagem["width"] * info_imagem["height"]
        if anotacao["area"] > 0.65 * area_imagem:
            continue

        if not objeto_esta_inteiro(anotacao, info_imagem, margem_borda=margem_borda):
            continue

        try:
            caminho_foto = garantir_imagem_local(pasta_imagens, info_imagem)
            foto_bgr = cv2.imread(caminho_foto)
            if foto_bgr is None:
                continue
        except Exception:
            continue

        foto_rgb = cv2.cvtColor(foto_bgr, cv2.COLOR_BGR2RGB)
        mascara_inteira = coco.annToMask(anotacao).astype(bool)
        recorte_img, recorte_masc = recortar_com_margem(
            foto_rgb,
            mascara_inteira,
            anotacao["bbox"],
            margem=margem_recorte,
        )

        contraste = calcular_contraste_cor(recorte_img, recorte_masc)
        if contraste < contraste_minimo:
            continue

        ids_escolhidos.append(id_anotacao)
        imagens_usadas.add(id_imagem)

    return ids_escolhidos


if __name__ == "__main__":
    print("Selecionando objetos inteiros e com alto contraste de cor...")
    ids = escolher_anotacoes_de_objetos(quantidade=10)
    coco = abrir_anotacoes()

    print(f"\nEncontrados {len(ids)} IDs aprovados:")
    for id_anot in ids:
        cat_id = coco.anns[id_anot]["category_id"]
        nome_cat = coco.cats[cat_id]["name"]
        print(f"  - ID {id_anot} ({nome_cat})")

    if ids:
        primeiro_id = ids[0]
        img, masc = carregar_instancia_coco(
            PASTA_IMAGENS_PADRAO,
            ARQUIVO_ANOTACOES_PADRAO,
            primeiro_id,
        )
        plt.subplot(1, 2, 1)
        plt.imshow(img)
        plt.title(f"Foto (ID {primeiro_id})")
        plt.subplot(1, 2, 2)
        plt.imshow(masc, cmap="gray")
        plt.title("Gabarito COCO")
        plt.show()