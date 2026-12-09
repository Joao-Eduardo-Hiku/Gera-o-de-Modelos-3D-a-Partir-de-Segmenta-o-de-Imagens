"""Leitura de series DICOM. Dono: A."""

from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

def carregar_serie_dicom(pasta, recorte=None):
    """Retorna o volume em HU e o espaçamento (z, y, x)"""

    pasta = Path(pasta)

    #Verifica se a pasta existe
    if not pasta.is_dir():
        raise FileNotFoundError(f"Pasta DICOM não encontrada: {pasta}")

    fatias = []

    #Leitura dos arquivos DICOM
    for arquivo in pasta.rglob("*"):
        if not arquivo.is_file():
            continue

        try:
            dicom = pydicom.dcmread(str(arquivo))

        except InvalidDicomError:
            continue

        #Ignora arquivos que não são imagens
        if(dicom.get("Modality") == "CT" and "PixelData" in dicom):
            fatias.append(dicom)

    #Verifica a quantidade de fatias
    if len(fatias) < 2:
        raise ValueError("A série deve possuir pelo menos duas fatias CT")

    #Evita misturar series diferentes
    series = {str(fatia.SeriesInstanceUID) for fatia in fatias}
    if len(series) > 1:
        raise ValueError("A pasta possui mais de uma série DICOM.")

    #Ordenação das fatias
    fatias.sort(key=lambda fatia: int(fatia.InstanceNumber))

    #Conversão dos pixels para HU
    imagens = []

    for fatia in fatias:
        pixels = fatia.pixel_array.astype(np.int32)
        slope = float(fatia.get("RescaleSlope", 1))
        intercept = float(fatia.get("RescaleIntercept", 0))
        imagem_hu = pixels * slope + intercept
        imagens.append(imagem_hu)

    #Empilhamento das fatias
    volume_hu = np.stack(imagens, axis=0)

    if volume_hu.ndim != 3:
        raise ValueError("Esperava-se uma série de fatias 2D")

    #Espaçamento entre os pixels
    dy, dx = map(float, fatias[0].PixelSpacing)

    #Espessura como valor inicial
    dz = float(fatias[0].get("SliceThickness", 0))

    #Calcula a distância entre as fatias
    if all(hasattr(f, "ImagePositionPatient") and hasattr(f, "ImageOrientationPatient") for f in fatias):
        orientacao = np.asarray(fatias[0].ImageOrientationPatient, dtype=float)
        normal = np.cross(orientacao[:3], orientacao[3:])
        posicoes = np.array([np.dot(np.asarray(f.ImagePositionPatient, dtype=float), normal) for f in fatias])

        distancias = np.abs(np.diff(posicoes))
        if np.any(distancias <= 0):
            raise ValueError("Existem fatias com posições repetidas")

        dz = float(np.median(distancias))

        if not np.allclose(distancias, dz, rtol=0.05, atol=0.01):
            raise ValueError("O espaçamento entre fatias não é uniforme")

    espacamento = (dz, dy, dx)
    
    if any(valor <= 0 for valor in espacamento):
        raise ValueError("O espaçamento inválido")

    #Recorte opcional da região de interesse

    if recorte is not None:
        volume_hu = volume_hu[recorte]

    if volume_hu.ndim != 3 or volume_hu.size == 0:
        raise ValueError("Recorte inválido")

    #Retorno do volume e do espaçamento
    return volume_hu, espacamento

