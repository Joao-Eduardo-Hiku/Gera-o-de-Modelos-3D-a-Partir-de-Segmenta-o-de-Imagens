from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from oct2py import Oct2Py
from modelo3d.leitura_dicom import carregar_serie_dicom

#Carrega a tomografia
volume, espacamento = carregar_serie_dicom("dados/dicom/torax")

print("Volume carregado:", volume.shape)

#Iniciliza o Octave
oc = Oct2Py()

try:
    #Localiza a pasta principal do projeto
    raiz = Path(__file__).resolve().parents[1]

    #Localiza a pasta do Octave
    pasta_octave = raiz / "octave"

    print("Pasta Octave:", pasta_octave)
    print("Pasta existe:", pasta_octave.exists())

    #Verifica se o arquivo existe
    arquivo = pasta_octave / "segmentar_volume.m"

    print("Arquivo existe:", arquivo.exists())

    if not arquivo.is_file():
        raise FileNotFoundError(arquivo)

    #Adiciona a pasta ao Octave
    oc.addpath(pasta_octave.as_posix())
    oc.eval("pkg load image")
    oc.eval("rehash")

    #Verifica se o Octave encontrou a funcao
    print("Funcao encontrada:")
    oc.eval("which segmentar_volume")

    print("Iniciando segmentação 3D...")

    inicio = perf_counter()

    #Executa a função Octave
    mascara = oc.feval("segmentar_volume", volume, 1.0, 300.0, nout=1)

    tempo = perf_counter() - inicio

finally:
    oc.exit()

#Converte para mascara booleana
mascara = np.asarray(mascara, dtype=bool)

assert mascara.shape == volume.shape

print("Segmentação concluída!")
print("Dimensões:", mascara.shape)
print("Voxels selecionados:", np.count_nonzero(mascara))
print(f"Tempo de execução: {tempo:.2f} segundos")

#Salva os resultados
Path("saídas").mkdir(exist_ok=True)

np.save("saídas/mascara_torax.npy", mascara)
np.save("saídas/espacamento_torax.npy", espacamento)

#Visualiza a fatia central
indice = volume.shape[0] // 2

fig, eixos = plt.subplots(1, 3, figsize=(15, 5))

eixos[0].imshow(volume[indice], cmap="gray", vmin=-200, vmax=1000)
eixos[0].set_title("Imagem Original")

eixos[1].imshow(mascara[indice], cmap="gray", vmin=0, vmax=1)
eixos[1].set_title("Máscara Segmentada")

eixos[2].imshow(volume[indice], cmap="gray", vmin=-200, vmax=1000)

sobreposicao = np.ma.masked_where(~mascara[indice], mascara[indice])

eixos[2].imshow(sobreposicao, cmap="autumn", alpha=0.6, vmin=0, vmax=1)
eixos[2].set_title("Sobreposição")

for eixo in eixos:
    eixo.axis("off")

plt.tight_layout()
plt.show()