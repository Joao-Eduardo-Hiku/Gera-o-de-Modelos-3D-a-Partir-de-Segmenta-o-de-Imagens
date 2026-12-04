"""Métricas de avaliação da segmentação e da projeção do modelo 3D."""

import cv2
import numpy as np


# Calcula o índice Dice (de 0 até 1) comparando duas máscaras 2D.
# Cálculo: (2 * pixels em comum) dividido pela soma dos pixels brancos das duas.
# Quanto mais perto de 1, mais parecidas as duas máscaras são.
def dice(mascara_a, mascara_b):
    a = np.asarray(mascara_a, dtype=bool)
    b = np.asarray(mascara_b, dtype=bool)

    soma_total = a.sum() + b.sum()
    if soma_total == 0:
        return 1.0

    intersecao = (a & b).sum()
    return float(2 * intersecao / soma_total)


# Calcula o índice IoU (de 0 até 1) comparando duas máscaras 2D.
# Cálculo: pixels em comum (interseção) dividido por todos os pixels brancos
# somados sem repetir (união). Vale 1 quando as máscaras são idênticas.
def iou(mascara_a, mascara_b):
    a = np.asarray(mascara_a, dtype=bool)
    b = np.asarray(mascara_b, dtype=bool)

    uniao = (a | b).sum()
    if uniao == 0:
        return 1.0

    intersecao = (a & b).sum()
    return float(intersecao / uniao)


# Desenha a "sombra" 2D do modelo 3D no mesmo tamanho da máscara original.
# Cálculo: cada vértice vem em (z, y, x); ignoramos o z, dividimos y e x pelo
# espaçamento e descontamos a borda de zeros adicionada no pseudovolume.
# Depois, cada triângulo (face) é pintado de branco na imagem 2D.
def projetar_malha_em_2d(
    vertices,
    faces,
    tamanho_imagem,
    espacamento=(1.0, 1.0, 1.0),
    borda=1,
):
    altura, largura = tamanho_imagem
    projecao = np.zeros((altura, largura), dtype=np.uint8)

    if len(vertices) == 0 or len(faces) == 0:
        return projecao.astype(bool)

    y_2d = np.round(vertices[:, 1] / espacamento[1] - borda)
    x_2d = np.round(vertices[:, 2] / espacamento[2] - borda)

    pontos_2d = np.column_stack([x_2d, y_2d]).astype(np.int32)
    triangulos_2d = pontos_2d[faces]

    cv2.fillPoly(projecao, list(triangulos_2d), 1)
    return projecao.astype(bool)


# Mede o quanto a silhueta (sombra 2D) do modelo 3D bate com a máscara segmentada.
def iou_da_projecao(
    vertices,
    faces,
    mascara_segmentada,
    espacamento=(1.0, 1.0, 1.0),
    borda=1,
):
    projecao = projetar_malha_em_2d(
        vertices,
        faces,
        mascara_segmentada.shape,
        espacamento=espacamento,
        borda=borda,
    )
    return iou(projecao, mascara_segmentada)


# Teste rápido. Rode na raiz do projeto: rodar src/modelo3d/metricas_segmentacao.py
if __name__ == "__main__":
    gabarito = np.zeros((100, 100), dtype=bool)
    gabarito[20:80, 20:80] = True

    mascara_deslocada = np.zeros((100, 100), dtype=bool)
    mascara_deslocada[20:80, 30:90] = True

    print("Dice (idênticas):", dice(gabarito, gabarito))
    print("IoU  (idênticas):", iou(gabarito, gabarito))
    print("Dice (deslocadas):", round(dice(gabarito, mascara_deslocada), 4))
    print("IoU  (deslocadas):", round(iou(gabarito, mascara_deslocada), 4))

    # Cria dois triângulos formando exatamente o quadrado [20:80, 20:80] no 3D.
    # Soma +1 em y e x para simular a borda de zeros do pseudovolume.
    vertices_teste = np.array([
        [5.0, 21.0, 21.0],
        [5.0, 21.0, 80.0],
        [5.0, 80.0, 80.0],
        [5.0, 80.0, 21.0],
    ])
    faces_teste = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ])

    nota_projecao = iou_da_projecao(vertices_teste, faces_teste, gabarito)
    print("IoU da projeção 3D -> 2D:", round(nota_projecao, 4))