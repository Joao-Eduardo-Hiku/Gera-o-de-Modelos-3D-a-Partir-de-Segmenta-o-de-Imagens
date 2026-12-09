import matplotlib.pyplot as plt

from modelo3d.leitura_dicom import carregar_serie_dicom

volume, espacamento = carregar_serie_dicom("dados/dicom/torax")

print("leitura concluída!")
print("Dimensões:", volume.shape)
print("Espaçamento:", espacamento)
print("Menor valor HU:", volume.min())
print("Maior valor HU:", volume.max())

#Seleciona a fatia central
indice = volume.shape[0] // 2

plt.imshow(volume[indice], cmap="gray", vmin=-200, vmax=100)

plt.title("Fatia central da tomografia")
plt.colorbar(label="HU")
plt.axis("off")
plt.show()

