"""Testes automáticos para o módulo pseudovolume.py."""

import sys
from pathlib import Path

import numpy as np

# Garante que o Python ache a pasta src mesmo rodando este arquivo direto.
PASTA_SRC = str(Path(__file__).resolve().parents[1] / "src")
if PASTA_SRC not in sys.path:
    sys.path.insert(0, PASTA_SRC)

from modelo3d.pseudovolume import mascara_para_volume


# Cria uma máscara 2D simples (um quadrado branco no meio) para usar nos testes.
def criar_mascara_quadrada():
    mascara = np.zeros((40, 40), dtype=bool)
    mascara[10:30, 10:30] = True
    return mascara


# Verifica se os 6 lados externos do bloco 3D estão totalmente vazios (False).
def bordas_estao_vazias(volume):
    return (
        not np.any(volume[0, :, :])
        and not np.any(volume[-1, :, :])
        and not np.any(volume[:, 0, :])
        and not np.any(volume[:, -1, :])
        and not np.any(volume[:, :, 0])
        and not np.any(volume[:, :, -1])
    )


# Testa se a extrusão gera o tamanho certo, mantém a máscara e fecha as bordas.
def test_extrusao_tamanho_e_conteudo():
    mascara = criar_mascara_quadrada()
    espessura = 12

    volume, espacamento = mascara_para_volume(
        mascara, modo="extrusao", espessura=espessura
    )

    # Cada eixo ganha +2 por causa da camada de 1 pixel vazio nos dois extremos.
    assert volume.dtype == bool
    assert espacamento == (1.0, 1.0, 1.0)
    assert volume.shape == (espessura + 2, 42, 42)
    assert bordas_estao_vazias(volume)

    # Todas as fatias internas devem ser iguais à máscara 2D original.
    for z in range(1, espessura + 1):
        assert np.array_equal(volume[z, 1:-1, 1:-1], mascara)


# Testa se a inflação é espelhada, fechada e mais grossa no meio que nas bordas.
def test_inflacao_simetria_e_formato():
    mascara = criar_mascara_quadrada()

    volume, espacamento = mascara_para_volume(
        mascara, modo="inflacao", fator_altura=0.8
    )

    assert volume.dtype == bool
    assert espacamento == (1.0, 1.0, 1.0)
    assert bordas_estao_vazias(volume)

    # Inverte a ordem das fatias em z para confirmar que cima e baixo são iguais.
    assert np.array_equal(volume, volume[::-1])

    # A fatia exatamente do meio deve ter o mesmo desenho da máscara original.
    fatia_do_meio = volume.shape[0] // 2
    assert np.array_equal(volume[fatia_do_meio, 1:-1, 1:-1], mascara)

    # O centro do quadrado (21, 21) precisa ser mais grosso que a quina (11, 11).
    espessura_no_centro = volume[:, 21, 21].sum()
    espessura_na_borda = volume[:, 11, 11].sum()
    assert espessura_no_centro > espessura_na_borda


# Testa se o código avisa com erro quando recebe uma máscara toda preta.
def test_erro_com_mascara_vazia():
    mascara_vazia = np.zeros((20, 20), dtype=bool)
    gerou_erro = False

    try:
        mascara_para_volume(mascara_vazia, modo="extrusao")
    except ValueError:
        gerou_erro = True

    assert gerou_erro


# Testa se o código avisa com erro quando recebe um nome de modo que não existe.
def test_erro_com_modo_invalido():
    mascara = criar_mascara_quadrada()
    gerou_erro = False

    try:
        mascara_para_volume(mascara, modo="modo_que_nao_existe")
    except ValueError:
        gerou_erro = True

    assert gerou_erro


# Permite rodar todos os testes direto com: rodar testes/teste_pseudovolume.py
if __name__ == "__main__":
    test_extrusao_tamanho_e_conteudo()
    test_inflacao_simetria_e_formato()
    test_erro_com_mascara_vazia()
    test_erro_com_modo_invalido()
    print("Todos os 4 testes de pseudovolume passaram!")