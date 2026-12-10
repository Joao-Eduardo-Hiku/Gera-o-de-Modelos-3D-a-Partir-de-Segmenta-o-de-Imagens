Links de download e lista exata das series DICOM e IDs do COCO usados.

## Imagens do COCO usadas (Fase 2, primeira rodada: 10 objetos)

Arquivo de anotações: instances_val2017.json (COCO 2017, conjunto val2017).
IDs das anotações, na ordem em que o programa as escolhe:

Encontrados 10 IDs aprovados:
  - ID 82667 (bottle)
  - ID 85818 (bottle)
  - ID 90714 (bottle)
  - ID 268893 (stop sign)
  - ID 268988 (stop sign)
  - ID 269191 (stop sign)

Para recuperar: python src/modelo3d/leitura_coco.py



rodar -c "import sys; sys.path.insert(0, 'src'); import matplotlib.pyplot as plt; from modelo3d.leitura_coco import *; ids = [79735, 82667, 82684, 84713, 85818, 88153, 90714, 268893, 268988, 269191]; fig, axs = plt.subplots(2, 5, figsize=(15, 6)); [(ax.imshow(carregar_instancia_coco(PASTA_IMAGENS_PADRAO, ARQUIVO_ANOTACOES_PADRAO, i)[0]), ax.set_title(f'ID {i}'), ax.axis('off')) for ax, i in zip(axs.flat, ids)]; plt.tight_layout(); plt.show()"



rodar src/modelo3d/principal.py imagem --imagem "C:\Users\JOAO EDUARDO\Downloads\teste.jpeg" --modo inflacao

rodar -c "import sys; sys.path.insert(0, 'src'); import matplotlib.pyplot as plt; from modelo3d.leitura_coco import *; img, _ = carregar_instancia_coco(PASTA_IMAGENS_PADRAO, ARQUIVO_ANOTACOES_PADRAO,  268893); plt.imshow(img); plt.show()"


rodar testes/teste_grabcut.py --id-coco 82667  --modo inflacao --gerar-3d




rodar src/modelo3d/principal.py imagem --id-coco  83672 --modo inflacao

rodar -c "import sys; sys.path.insert(0, 'src'); import matplotlib.pyplot as plt; from modelo3d.leitura_coco import *; img, _ = carregar_instancia_coco(PASTA_IMAGENS_PADRAO, ARQUIVO_ANOTACOES_PADRAO, 83672); plt.imshow(img); plt.show()"