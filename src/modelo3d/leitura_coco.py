"""Leitura de fotos de objetos do COCO"""

import os
import urllib.request

import cv2
from pycocotools.coco import COCO

ARQUIVO_ANOTACOES_PADRAO = "dados/coco/annotations/instances_val2017.json"
PASTA_IMAGENS_PADRAO = "dados/coco/imagens"
CATEGORIAS_DE_OBJETOS_SIMPLES = [
    "bottle", "cup", "banana", "apple", "orange", "vase", "clock", "bowl",
]

# Objeto a menos de 3 pixels da borda da foto conta como "encostado na borda".
FOLGA_DA_BORDA = 3

# Guarda os arquivos de anotações já abertos, para não abrir de novo a cada foto.
anotacoes_ja_abertas = {}


# Abre o arquivo de anotações do COCO. Só abre na primeira vez.
def abrir_anotacoes(arquivo_anotacoes):
    if arquivo_anotacoes not in anotacoes_ja_abertas:
        anotacoes_ja_abertas[arquivo_anotacoes] = COCO(arquivo_anotacoes)
    return anotacoes_ja_abertas[arquivo_anotacoes]


# Diz se o objeto aparece inteiro na foto, sem encostar em nenhuma borda.
def objeto_esta_inteiro_na_foto(anotacao, informacoes_da_foto):
    x, y, largura, altura = anotacao["bbox"]
    encosta_na_esquerda = x <= FOLGA_DA_BORDA
    encosta_em_cima = y <= FOLGA_DA_BORDA
    encosta_na_direita = x + largura >= informacoes_da_foto["width"] - FOLGA_DA_BORDA
    encosta_embaixo = y + altura >= informacoes_da_foto["height"] - FOLGA_DA_BORDA

    return not (
        encosta_na_esquerda
        or encosta_em_cima
        or encosta_na_direita
        or encosta_embaixo
    )


# Lista os objetos de uma categoria que servem para o projeto:
# não é grupo de objetos, é grande o bastante, está inteiro e é de uma foto diferente.
def listar_candidatas_da_categoria(coco, nome_categoria, area_minima):
    id_categoria = coco.getCatIds(catNms=[nome_categoria])
    candidatas = []
    fotos_ja_usadas = set()

    for id_anotacao in sorted(coco.getAnnIds(catIds=id_categoria)):
        anotacao = coco.anns[id_anotacao]
        informacoes_da_foto = coco.imgs[anotacao["image_id"]]

        if anotacao["iscrowd"] == 1:
            continue
        if anotacao["area"] < area_minima:
            continue
        if not objeto_esta_inteiro_na_foto(anotacao, informacoes_da_foto):
            continue
        if anotacao["image_id"] in fotos_ja_usadas:
            continue

        candidatas.append(id_anotacao)
        fotos_ja_usadas.add(anotacao["image_id"])

    return candidatas


# Escolhe os objetos que serão usados, alternando entre as categorias
# (1 de cada, depois mais 1 de cada...) até chegar na quantidade pedida.
# A escolha sempre dá o mesmo resultado, para a dupla usar as mesmas imagens.
def escolher_anotacoes_de_objetos(
    arquivo_anotacoes=ARQUIVO_ANOTACOES_PADRAO,
    quantidade=10,
    area_minima=20000,
    categorias=CATEGORIAS_DE_OBJETOS_SIMPLES,
):
    coco = abrir_anotacoes(arquivo_anotacoes)

    candidatas_por_categoria = {}
    for nome_categoria in categorias:
        candidatas_por_categoria[nome_categoria] = listar_candidatas_da_categoria(
            coco, nome_categoria, area_minima
        )

    escolhidas = []
    for numero_da_rodada in range(quantidade):
        for nome_categoria in categorias:
            lista = candidatas_por_categoria[nome_categoria]
            if numero_da_rodada < len(lista):
                escolhidas.append(lista[numero_da_rodada])

    return escolhidas[:quantidade]


# Baixa a foto do site do COCO se ela ainda não estiver na pasta.
def baixar_foto_se_necessario(informacoes_da_foto, pasta_imagens):
    os.makedirs(pasta_imagens, exist_ok=True)
    caminho_da_foto = os.path.join(pasta_imagens, informacoes_da_foto["file_name"])

    if not os.path.exists(caminho_da_foto):
        urllib.request.urlretrieve(informacoes_da_foto["coco_url"], caminho_da_foto)

    return caminho_da_foto


# Calcula o retângulo do recorte: caixa do objeto + margem, sem sair da foto.
# esquerda = x - margem (mínimo 0) e direita = x + largura + margem (máximo = largura da foto).
# Cima e baixo seguem a mesma ideia, com y e altura.
# Exemplo: x=50, largura=100, margem=10 -> esquerda=40 e direita=160.
def calcular_limites_do_recorte(caixa_do_objeto, largura_da_foto, altura_da_foto, margem):
    x, y, largura, altura = caixa_do_objeto
    esquerda = max(int(x - margem), 0)
    cima = max(int(y - margem), 0)
    direita = min(int(x + largura + margem), largura_da_foto)
    baixo = min(int(y + altura + margem), altura_da_foto)

    return esquerda, cima, direita, baixo


# Entrega a foto recortada ao redor do objeto e o contorno certo (gabarito).
# O gabarito é uma imagem de verdadeiro/falso: verdadeiro onde está o objeto.
def carregar_instancia_coco(pasta_imagens, arquivo_anotacoes, id_anotacao, margem=10):
    coco = abrir_anotacoes(arquivo_anotacoes)
    anotacao = coco.anns[id_anotacao]
    informacoes_da_foto = coco.imgs[anotacao["image_id"]]

    caminho_da_foto = baixar_foto_se_necessario(informacoes_da_foto, pasta_imagens)
    foto_em_bgr = cv2.imread(caminho_da_foto)
    if foto_em_bgr is None:
        raise FileNotFoundError(f"Não consegui abrir a foto: {caminho_da_foto}")

    foto_completa = cv2.cvtColor(foto_em_bgr, cv2.COLOR_BGR2RGB)
    gabarito_completo = coco.annToMask(anotacao).astype(bool)

    esquerda, cima, direita, baixo = calcular_limites_do_recorte(
        anotacao["bbox"],
        informacoes_da_foto["width"],
        informacoes_da_foto["height"],
        margem,
    )
    imagem_recortada = foto_completa[cima:baixo, esquerda:direita]
    gabarito_recortado = gabarito_completo[cima:baixo, esquerda:direita]

    return imagem_recortada, gabarito_recortado


# Teste rápido. Rode na raiz do projeto: python src/modelo3d/leitura_coco.py
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    ids_escolhidos = escolher_anotacoes_de_objetos()
    coco = abrir_anotacoes(ARQUIVO_ANOTACOES_PADRAO)
    print("IDs escolhidos (anote em dados/README.md):", ids_escolhidos)

    for id_anotacao in ids_escolhidos:
        imagem, gabarito = carregar_instancia_coco(
            PASTA_IMAGENS_PADRAO, ARQUIVO_ANOTACOES_PADRAO, id_anotacao
        )
        nome_do_objeto = coco.cats[coco.anns[id_anotacao]["category_id"]]["name"]
        print(id_anotacao, nome_do_objeto, "tamanho da imagem:", imagem.shape)

    imagem, gabarito = carregar_instancia_coco(
        PASTA_IMAGENS_PADRAO, ARQUIVO_ANOTACOES_PADRAO, ids_escolhidos[0]
    )
    figura, (grafico_foto, grafico_gabarito) = plt.subplots(1, 2)
    grafico_foto.imshow(imagem)
    grafico_foto.set_title("Foto recortada")
    grafico_gabarito.imshow(gabarito, cmap="gray")
    grafico_gabarito.set_title("Gabarito do COCO")
    plt.show()