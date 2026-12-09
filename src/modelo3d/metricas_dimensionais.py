"""Metricas dimensionais da reconstrucao DICOM"""

import numpy as np

def calcular_erro_percentual(referencia, reconstruido):
    #Calcula o erro percentual absoluto.

    referencia = float(referencia)
    reconstruido = float(reconstruido)

    if not np.isfinite(referencia) or referencia <= 0:
        raise ValueError("Dimensão de referência inválida.")

    if not np.isfinite(reconstruido) or reconstruido < 0:
        raise ValueError("Dimensão reconstruída inválida.")

    erro = abs(reconstruido - referencia)
    erro = (erro / referencia) * 100

    return erro


def dimensoes_mascara(mascara, espacamento):
    #Calcula as dimensoes externas da mascara em mm

    mascara = np.asarray(mascara, dtype=bool)
    espacamento = np.asarray(espacamento, dtype=float)

    if mascara.ndim != 3:
        raise ValueError("A máscara deve ser tridimensional.")

    if espacamento.shape != (3,):
        raise ValueError("Espaçamento inválido.")

    if not np.all(np.isfinite(espacamento)):
        raise ValueError("Espaçamento inválido.")

    if np.any(espacamento <= 0):
        raise ValueError("Espaçamento deve ser positivo.")

    if not np.any(mascara):
        raise ValueError("A máscara está vázia.")

    #Identifica os limites ocupados em cada eixo
    z = np.flatnonzero(np.any(mascara, axis=(1, 2)))
    y = np.flatnonzero(np.any(mascara, axis=(0, 2)))
    x = np.flatnonzero(np.any(mascara, axis=(0, 1)))

    #Quantidade de voxels entre os extremos
    dimensoes = np.array([
        z[-1] - z[0] + 1,
        y[-1] - y[0] + 1,
        x[-1] - x[0] + 1
    ])

    #Conversao de voxels para milimetros
    return dimensoes * espacamento


def dimensoes_malha(vertices):
    #Calcula as dimensões externas da malha

    vertices = np.asarray(vertices, dtype=float)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Vértices inválidos.")

    if len(vertices) == 0:
        raise ValueError("A malha est vázia.")

    if not np.all(np.isfinite(vertices)):
        raise ValueError("Vértices inválidos.")

    minimo = np.min(vertices, axis=0)
    maximo = np.max(vertices, axis=0)

    return maximo - minimo

def comparar_dimensoes(referencia, reconstruido):
    #Compara dimensões na ordem (z, y, x)

    referencia = np.asarray(referencia, dtype=float)
    reconstruido = np.asarray(reconstruido, dtype=float)

    if referencia.shape != (3,) or reconstruido.shape != (3,):
        raise ValueError("Esperadas tres dimensoes.")

    resultados = {}

    for i, eixo in enumerate(["z", "y", "x"]):
        erro = calcular_erro_percentual(referencia[i], reconstruido[i])

        resultados[eixo] = {
            "referencia_mm": float(referencia[i]),
            "malha_mm": float(reconstruido[i]),
            "erro_percentual": float(erro)
        }

    resultados["erro_medio_axial"] = (
        resultados["y"]["erro_percentual"]
        + resultados["x"]["erro_percentual"]
    ) / 2

    resultados["erro_medio_3d"] = float(np.mean([
        resultados["z"]["erro_percentual"],
        resultados["y"]["erro_percentual"],
        resultados["x"]["erro_percentual"]
    ]))

    return resultados


def calcular_metricas_dimensionais(mascara, espacamento, vertices):
    #Compara a máscara segmentada com a malha

    referencia = dimensoes_mascara(mascara, espacamento)

    reconstruido = dimensoes_malha(vertices)

    return comparar_dimensoes(referencia, reconstruido)


def exibir_metricas_dimensionais(resultados):
    print("\n" + "=" * 50)
    print("METRICAS DIMENSIONAIS")
    print("=" * 50)

    for eixo in ["z", "y", "x"]:
        dados = resultados[eixo]

        print(f"\nEixo {eixo.upper()}")
        print(f"Referencia: {dados['referencia_mm']:.4f} mm")
        print(f"Malha: {dados['malha_mm']:.4f} mm")
        print(f"Erro: {dados['erro_percentual']:.4f}%")

    print(
        f"\nErro medio axial: "
        f"{resultados['erro_medio_axial']:.4f}%"
    )

    print(
        f"Erro medio 3D: "
        f"{resultados['erro_medio_3d']:.4f}%"
    )