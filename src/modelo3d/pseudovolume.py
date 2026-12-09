"""Transforma uma máscara 2D em um volume 3D (extrusão ou inflação)."""

import numpy as np
from scipy.ndimage import distance_transform_edt


# Converte uma máscara 2D (verdadeiro/falso) em um volume 3D fechado.
# Devolve o volume booleano no formato (z, y, x) e o espaçamento (1.0, 1.0, 1.0).
def mascara_para_volume(mascara, modo="extrusao", espessura=20, fator_altura=1.0):
    mascara_bool = np.asarray(mascara, dtype=bool)

    if not np.any(mascara_bool):
        raise ValueError("A máscara está vazia. Não há objeto para virar 3D.")

    if modo == "extrusao":
        volume = gerar_extrusao(mascara_bool, espessura)
    elif modo == "inflacao":
        volume = gerar_inflacao(mascara_bool, fator_altura)
    else:
        raise ValueError(f"Modo inválido: '{modo}'. Use 'extrusao' ou 'inflacao'.")

    volume_bool = adicionar_borda_de_zeros(volume)
    espacamento = (1.0, 1.0, 1.0)

    return volume_bool, espacamento


# Empilha várias cópias iguais da máscara 2D para criar um bloco de espessura fixa.
def gerar_extrusao(mascara_bool, espessura):
    quantidade_fatias = int(espessura)

    if quantidade_fatias < 1:
        raise ValueError("A espessura precisa ser pelo menos 1.")

    fatias = [mascara_bool] * quantidade_fatias
    volume = np.stack(fatias, axis=0)

    return volume


# Infla a máscara 2D deixando o meio mais grosso e as bordas mais finas.
# Cálculo: a transformada de distância mede quantos pixels cada ponto está longe
# da borda do objeto; multiplicamos por fator_altura para definir a meia-altura
# e espelhamos de -meia_profundidade até +meia_profundidade no eixo z.
def gerar_inflacao(mascara_bool, fator_altura):
    if fator_altura <= 0:
        raise ValueError("O fator_altura precisa ser maior que zero.")

    distancias = distance_transform_edt(mascara_bool)
    alturas = distancias * fator_altura
    meia_profundidade = max(int(np.ceil(np.max(alturas))), 1)

    quantidade_fatias = 2 * meia_profundidade + 1
    altura, largura = mascara_bool.shape
    volume = np.zeros((quantidade_fatias, altura, largura), dtype=bool)

    for indice, z in enumerate(range(-meia_profundidade, meia_profundidade + 1)):
        volume[indice] = mascara_bool & (abs(z) <= alturas)

    return volume


# Coloca uma camada de False (zeros) nos 6 lados do bloco 3D.
# Isso garante que o objeto não encoste nas paredes e fique fechado no 3D.
def adicionar_borda_de_zeros(volume):
    return np.pad(volume, pad_width=1, mode="constant", constant_values=False)


# Teste rápido visual. Rode na raiz do projeto: python src/modelo3d/pseudovolume.py
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    mascara_teste = np.zeros((100, 100), dtype=bool)
    mascara_teste[20:80, 25:75] = True

    volume_ext, _ = mascara_para_volume(mascara_teste, modo="extrusao", espessura=30)
    volume_inf, _ = mascara_para_volume(mascara_teste, modo="inflacao", fator_altura=0.8)

    print("Tamanho extrusão (z, y, x):", volume_ext.shape)
    print("Tamanho inflação (z, y, x):", volume_inf.shape)

    linha_do_meio = mascara_teste.shape[0] // 2 + 1

    figura, graficos = plt.subplots(1, 3, figsize=(12, 4))
    graficos[0].imshow(mascara_teste, cmap="gray")
    graficos[0].set_title("Máscara 2D (frente)")

    graficos[1].imshow(volume_ext[:, linha_do_meio, :], cmap="gray")
    graficos[1].set_title("Extrusão (vista de lado)")

    graficos[2].imshow(volume_inf[:, linha_do_meio, :], cmap="gray")
    graficos[2].set_title("Inflação (vista de lado)")

    plt.tight_layout()
    plt.show()