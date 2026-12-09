"""Teste da integração automática com o Blender"""

from modelo3d.integracao_blender import(
    localizar_blender,
    abrir_blender
)

print("Procurando instalação do Blender...")

executavel = localizar_blender()

print("Blender encontrado:", executavel)

abrir_blender(
    "saídas/torax_sem_suavizacao/modelo.stl",
    modo="dicom"
)

print("Comando de abertura enviado!")