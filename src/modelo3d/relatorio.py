"""Gera relatórios visuais (PNG) e de métricas (MD) para as Fases 1 e 2."""

import os

import matplotlib
import numpy as np

# Evita tentar abrir janela na tela quando o objetivo é apenas salvar a figura.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Desenha uma prévia 3D da malha usando pontos amostrados para não travar o gráfico.
# Cálculo: se a malha tiver muitos vértices, pega no máximo 8000 pontos igualmente
# espaçados para mostrar o formato 3D rapidamente sem deixar o desenho lento.
def desenhar_previa_malha_3d(grafico_3d, vertices, titulo="Malha 3D"):
    pontos = np.asarray(vertices, dtype=float)

    if len(pontos) == 0:
        grafico_3d.set_title(f"{titulo} (vazia)")
        return

    limite_pontos = 8000
    if len(pontos) > limite_pontos:
        indices = np.linspace(0, len(pontos) - 1, limite_pontos, dtype=int)
        pontos = pontos[indices]

    grafico_3d.scatter(
        pontos[:, 2],
        pontos[:, 1],
        pontos[:, 0],
        s=1,
        c=pontos[:, 0],
        cmap="viridis",
    )
    grafico_3d.set_title(titulo)
    grafico_3d.set_xlabel("X")
    grafico_3d.set_ylabel("Y")
    grafico_3d.set_zlabel("Z")


# Transforma o dicionário de métricas em linhas de texto fáceis de ler.
def formatar_metricas_em_texto(metricas, nivel=0):
    linhas = []
    recuo = "  " * nivel

    for chave, valor in metricas.items():
        if isinstance(valor, dict):
            linhas.append(f"{recuo}- **{chave}:**")
            linhas.extend(formatar_metricas_em_texto(valor, nivel + 1))
        elif isinstance(valor, float):
            linhas.append(f"{recuo}- **{chave}:** {valor:.4f}")
        else:
            linhas.append(f"{recuo}- **{chave}:** {valor}")

    return linhas


# Salva o resumo escrito das métricas em formato Markdown (.md).
def salvar_resumo_texto(caminho_md, titulo, metricas, nome_imagem_painel):
    linhas = [
        f"# {titulo}",
        "",
        f"![Painel visual]({nome_imagem_painel})",
        "",
        "## Métricas da execução",
        "",
    ]
    linhas.extend(formatar_metricas_em_texto(metricas))

    with open(caminho_md, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(linhas) + "\n")


# Gera o relatório da Fase 2 (foto original, gabarito opcional, máscara e malha 3D).
def gerar_relatorio_imagem(
    pasta_saida,
    imagem,
    mascara,
    vertices,
    faces,
    metricas,
    gabarito=None,
    nome_base="relatorio_imagem",
):
    os.makedirs(pasta_saida, exist_ok=True)
    caminho_png = os.path.join(pasta_saida, f"{nome_base}.png")
    caminho_md = os.path.join(pasta_saida, f"{nome_base}.md")

    total_paineis = 4 if gabarito is not None else 3
    figura = plt.figure(figsize=(4 * total_paineis, 4))

    grafico_foto = figura.add_subplot(1, total_paineis, 1)
    grafico_foto.imshow(imagem)
    grafico_foto.set_title("Imagem original")
    grafico_foto.axis("off")

    posicao_atual = 2
    if gabarito is not None:
        grafico_gab = figura.add_subplot(1, total_paineis, posicao_atual)
        grafico_gab.imshow(gabarito, cmap="gray")
        grafico_gab.set_title("Gabarito (COCO)")
        grafico_gab.axis("off")
        posicao_atual += 1

    grafico_masc = figura.add_subplot(1, total_paineis, posicao_atual)
    grafico_masc.imshow(mascara, cmap="gray")
    grafico_masc.set_title("Máscara segmentada")
    grafico_masc.axis("off")

    grafico_3d = figura.add_subplot(1, total_paineis, posicao_atual + 1, projection="3d")
    desenhar_previa_malha_3d(grafico_3d, vertices, titulo=f"Malha ({len(faces)} faces)")

    plt.tight_layout()
    figura.savefig(caminho_png, dpi=150)
    plt.close(figura)

    salvar_resumo_texto(
        caminho_md,
        titulo="Relatório de Execução - Fase 2 (Imagem 2D)",
        metricas=metricas,
        nome_imagem_painel=os.path.basename(caminho_png),
    )

    return caminho_png, caminho_md


# Gera o relatório da Fase 1 (fatia central do DICOM, fatia da máscara e malha 3D).
def gerar_relatorio_dicom(
    pasta_saida,
    volume_hu,
    mascara,
    vertices,
    faces,
    metricas,
    nome_base="relatorio_dicom",
):
    os.makedirs(pasta_saida, exist_ok=True)
    caminho_png = os.path.join(pasta_saida, f"{nome_base}.png")
    caminho_md = os.path.join(pasta_saida, f"{nome_base}.md")

    fatia_meio = volume_hu.shape[0] // 2
    figura = plt.figure(figsize=(12, 4))

    grafico_dicom = figura.add_subplot(1, 3, 1)
    grafico_dicom.imshow(volume_hu[fatia_meio], cmap="gray")
    grafico_dicom.set_title(f"Fatia DICOM (z={fatia_meio})")
    grafico_dicom.axis("off")

    grafico_masc = figura.add_subplot(1, 3, 2)
    grafico_masc.imshow(mascara[fatia_meio], cmap="gray")
    grafico_masc.set_title(f"Máscara 3D (z={fatia_meio})")
    grafico_masc.axis("off")

    grafico_3d = figura.add_subplot(1, 3, 3, projection="3d")
    desenhar_previa_malha_3d(grafico_3d, vertices, titulo=f"Malha ({len(faces)} faces)")

    plt.tight_layout()
    figura.savefig(caminho_png, dpi=150)
    plt.close(figura)

    salvar_resumo_texto(
        caminho_md,
        titulo="Relatório de Execução - Fase 1 (DICOM)",
        metricas=metricas,
        nome_imagem_painel=os.path.basename(caminho_png),
    )

    return caminho_png, caminho_md


# Teste rápido sem precisar de arquivos externos.
if __name__ == "__main__":
    foto_teste = np.zeros((60, 60, 3), dtype=np.uint8)
    foto_teste[15:45, 15:45] = [200, 120, 50]

    mascara_teste = np.zeros((60, 60), dtype=bool)
    mascara_teste[15:45, 15:45] = True

    vertices_teste = np.array([
        [0, 15, 15], [0, 15, 45], [0, 45, 45], [0, 45, 15],
        [10, 15, 15], [10, 15, 45], [10, 45, 45], [10, 45, 15],
    ], dtype=float)
    faces_teste = np.array([[0, 1, 2], [0, 2, 3]])

    metricas_teste = {
        "modo": "extrusao",
        "dice": 1.0,
        "iou": 1.0,
        "malha": {"vertices": 8, "faces": 2, "watertight": True},
    }

    png, md = gerar_relatorio_imagem(
        "saidas/teste_relatorio",
        foto_teste,
        mascara_teste,
        vertices_teste,
        faces_teste,
        metricas_teste,
        gabarito=mascara_teste,
    )
    print("Relatório de teste salvo em:", png, "e", md)