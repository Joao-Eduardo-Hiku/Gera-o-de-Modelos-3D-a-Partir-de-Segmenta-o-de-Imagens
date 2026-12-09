"""Integração automática com Blender"""

import os
import shutil
import subprocess

from pathlib import Path

def localizar_blender():
    #Localiza o executavel do Blender

    #Verifica uma variável de ambiente
    caminho_env = os.environ.get("BLENDER_PATH")

    if caminho_env:
        caminho = Path(caminho_env)

        if caminho.is_file():
            return caminho

    #Procura no PATH do sistema
    executavel = shutil.which("blender")

    if executavel:
        return Path(executavel)

    #Procura nas intalações do Windows
    pastas = [
        Path("C:/Program Files/Blender Foundation"),
        Path("C:/Program Files (x86)/Blender Foundation")
    ]

    for pasta in pastas:
        if pasta.exists():
            instalacoes = sorted(
                pasta.glob("Blender*/blender.exe"),
                reverse=True
            )

            if instalacoes:
                return instalacoes[0]

    raise FileNotFoundError(
        "Blender não encontrado. "
        "Configure a variável BLENDER_PATH."
    )

def abrir_blender(caminho_modelo, modo="dicom"):
    #Abre um modelo STL ou OBJ no Blender.

    caminho_modelo = Path(caminho_modelo).resolve()

    if not caminho_modelo.is_file():
        raise FileNotFoundError(f"Modelo não encontrado: {caminho_modelo}")

    if caminho_modelo.suffix.lower() not in (".stl", ".obj"):
        raise ValueError("Formato de modelo não suportado.")

    if modo not in ("dicom", "imagem"):
        raise ValueError("Modo inválido.")

    #Localiza o Blender
    executavel = localizar_blender()

    #Localiza a raiz do projeto
    raiz = Path(__file__).resolve().parents[2]

    script = raiz  / "blender" / "importar_modelo.py"

    if not script.is_file():
        raise FileNotFoundError(script)

    #Monta o comando de execução
    comando = [
        str(executavel),
        "--factory-startup",
        "--python",
        str(script),
        "--",
        str(caminho_modelo),
        modo
    ]

    print("Blender localizado:", executavel)
    print("Abrindo modelo:", caminho_modelo)

    processo = subprocess.Popen(comando)

    return processo