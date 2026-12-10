import sys
import matplotlib.pyplot as plt

sys.path.insert(0, "src")

from modelo3d.leitura_coco import (
    ARQUIVO_ANOTACOES_PADRAO,
    PASTA_IMAGENS_PADRAO,
    carregar_instancia_coco,
    escolher_anotacoes_de_objetos,
)
from modelo3d.ponte_octave import iniciar_octave


# Testa a leitura do COCO junto com a segmentação feita no Octave.
def testar_segmentacao():
    ids_escolhidos = escolher_anotacoes_de_objetos()
    primeiro_id = ids_escolhidos[0]

    imagem, gabarito = carregar_instancia_coco(
        PASTA_IMAGENS_PADRAO,
        ARQUIVO_ANOTACOES_PADRAO,
        primeiro_id,
    )

    octave = iniciar_octave()
    mascara_obtida = octave.segmentar_imagem(imagem, 1.0)
    octave.exit()

    # Garante que a máscara venha como verdadeiro/falso no Python.
    mascara_obtida = mascara_obtida.astype(bool)

    print("Tamanho da foto:", imagem.shape)
    print("Tamanho da máscara obtida:", mascara_obtida.shape)

    mostrar_comparacao(imagem, gabarito, mascara_obtida)


# Abre uma janela comparando a foto, o gabarito do COCO e a nossa máscara.
def mostrar_comparacao(imagem, gabarito, mascara_obtida):
    figura, graficos = plt.subplots(1, 3, figsize=(12, 4))

    graficos[0].imshow(imagem)
    graficos[0].set_title("Foto recortada")

    graficos[1].imshow(gabarito, cmap="gray")
    graficos[1].set_title("Gabarito do COCO")

    graficos[2].imshow(mascara_obtida, cmap="gray")
    graficos[2].set_title("Máscara do Octave")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    testar_segmentacao()