"""Converte uma máscara binária 2D em um pseudovolume 3D fechado (extrusão ou inflação)."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


# Empilha cópias da máscara 2D com espessura fixa e envolve com camada de zeros.
def criar_volume_extrusao(mascara_bool, espessura):
    if espessura < 1:
        raise ValueError("A espessura deve ser pelo menos 1.")

    volume_interno = np.repeat(mascara_bool[np.newaxis, :, :], int(espessura), axis=0)
    return np.pad(volume_interno, pad_width=1, mode="constant", constant_values=False)


# Infla a máscara 2D com perfil elíptico suavizado, espelhado em Z para formar sólido fechado.
def criar_volume_inflacao(mascara_bool, fator_altura):
    if fator_altura <= 0:
        raise ValueError("O fator de altura deve ser maior que zero.")

    distancias = distance_transform_edt(mascara_bool)
    raio_maximo = float(distancias.max())

    # Perfil elíptico: elimina a crista linear (efeito telhado/pirâmide).
    perfil_eliptico = np.sqrt(
        np.maximum(0.0, 2.0 * raio_maximo * distancias - distancias ** 2)
    )

    # Suavização leve para arredondar transições em partes estreitas (ex.: gargalos).
    sigma_altura = max(0.8, raio_maximo * 0.12)
    perfil_suavizado = gaussian_filter(perfil_eliptico, sigma=sigma_altura)

    # Garante altura mínima de 1 fatia dentro da silhueta e zero absoluto fora dela.
    alturas = np.where(
        mascara_bool,
        np.maximum(perfil_suavizado * float(fator_altura), 1.0),
        0.0,
    )

    meia_altura_max = max(1, int(np.ceil(alturas.max())))
    eixo_z = np.arange(-meia_altura_max, meia_altura_max + 1, dtype=float)

    volume_interno = mascara_bool[np.newaxis, :, :] & (
        np.abs(eixo_z[:, np.newaxis, np.newaxis]) <= alturas[np.newaxis, :, :]
    )

    # Camada de zeros em todas as bordas garante malha fechada (watertight) no Marching Cubes.
    return np.pad(volume_interno, pad_width=1, mode="constant", constant_values=False)


# Interface principal: recebe máscara 2D e retorna (volume_bool, espacamento).
def mascara_para_volume(mascara, modo="extrusao", espessura=20, fator_altura=1.0):
    mascara_bool = np.asarray(mascara, dtype=bool)

    if mascara_bool.ndim != 2:
        raise ValueError("A máscara deve ser bidimensional (2D).")

    if not np.any(mascara_bool):
        raise ValueError("A máscara está vazia.")

    if modo == "extrusao":
        volume_bool = criar_volume_extrusao(mascara_bool, espessura)
    elif modo == "inflacao":
        volume_bool = criar_volume_inflacao(mascara_bool, fator_altura)
    else:
        raise ValueError(f"Modo inválido: '{modo}'. Use 'extrusao' ou 'inflacao'.")

    espacamento = (1.0, 1.0, 1.0)
    return volume_bool, espacamento


if __name__ == "__main__":
    mascara_teste = np.zeros((40, 40), dtype=bool)
    mascara_teste[10:30, 10:30] = True

    vol_ext, esp_ext = mascara_para_volume(mascara_teste, modo="extrusao", espessura=10)
    vol_inf, esp_inf = mascara_para_volume(mascara_teste, modo="inflacao", fator_altura=1.0)

    print("Extrusão -> formato:", vol_ext.shape, "| espaçamento:", esp_ext)
    print("Inflação -> formato:", vol_inf.shape, "| simétrico em Z:", np.array_equal(vol_inf, vol_inf[::-1]))