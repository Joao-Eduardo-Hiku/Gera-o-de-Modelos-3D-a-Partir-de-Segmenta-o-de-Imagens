
import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import os
import sys
import subprocess
import threading
import queue
import tempfile
import time
import math


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

#Localização do projeto
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
SRC = RAIZ_PROJETO / "src" / "modelo3d"


class Interface(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Reconstrução de Modelos 3D")
        self.geometry("1100x850")
        self.minsize(900, 650)

        # Controle do processamento
        self.processando = False
        self.fila_logs = queue.Queue()
        self.botoes_execucao = []

        self.criar_interface()

        # Verifica periodicamente os logs
        self.after(100, self.atualizar_logs)

        # Controle de fechamento da janela
        self.protocol("WM_DELETE_WINDOW", self.fechar_interface)

    #Janela principal
    def criar_interface(self):

        self.titulo = ctk.CTkLabel(
            self,
            text="Reconstrução de Modelos 3D",
            font=("Arial", 28, "bold")
        )
        self.titulo.pack(pady=(25, 5))

        self.subtitulo = ctk.CTkLabel(
            self,
            text="Processamento Digital de Imagens",
            font=("Arial", 15),
            text_color="gray"
        )
        self.subtitulo.pack(pady=(0, 20))

        # Abas
        self.abas = ctk.CTkTabview(
            self,
            corner_radius=12
        )
        self.abas.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(0, 10)
        )

        self.aba_dicom = self.abas.add("DICOM")
        self.aba_imagem = self.abas.add("Imagem 2D")
        self.aba_lote = self.abas.add(
            "Processamento em lote"
        )

        self.criar_aba_dicom()
        self.criar_aba_imagem()
        self.criar_aba_lote()

        self.criar_painel_logs()

    #Outros métodos interface
    def selecionar_pasta(self, variavel):

        pasta = filedialog.askdirectory(
            title="Selecionar pasta",
            initialdir=str(RAIZ_PROJETO)
        )

        if pasta:
            variavel.set(pasta)

    def selecionar_arquivo(self, variavel):

        arquivo = filedialog.askopenfilename(
            title="Selecionar imagem",
            initialdir=str(RAIZ_PROJETO),
            filetypes=[
                ("Imagens", "*.png *.jpg *.jpeg *.webp"),
                ("Todos os arquivos", "*.*")
            ]
        )

        if arquivo:
            variavel.set(arquivo)

    def criar_secao(self, painel, titulo, linha):

        ctk.CTkLabel(
            painel,
            text=titulo,
            font=("Arial", 20, "bold")
        ).grid(
            row=linha,
            column=0,
            columnspan=3,
            sticky="w",
            pady=(20, 10)
        )

    def criar_campo(self, painel, titulo, variavel, linha):

        ctk.CTkLabel(
            painel,
            text=titulo
        ).grid(
            row=linha,
            column=0,
            padx=10,
            pady=10,
            sticky="w"
        )

        campo = ctk.CTkEntry(
            painel,
            textvariable=variavel
        )

        campo.grid(
            row=linha,
            column=1,
            padx=10,
            pady=10,
            sticky="ew"
        )

        return campo

    def criar_campo_pasta(
        self, painel, titulo, variavel, linha
    ):

        campo = self.criar_campo(
            painel,
            titulo,
            variavel,
            linha
        )

        botao = ctk.CTkButton(
            painel,
            text="Procurar",
            width=100,
            command=lambda: self.selecionar_pasta(
                variavel
            )
        )
        botao.grid(
            row=linha,
            column=2,
            padx=10,
            pady=10
        )

        return campo, botao

    def resolver_caminho(self, caminho):

        caminho = Path(caminho).expanduser()

        if not caminho.is_absolute():
            caminho = RAIZ_PROJETO / caminho

        return caminho.resolve()

    #Controles reutilizados nas novas abas
    def painel(self, aba):
        painel = ctk.CTkScrollableFrame(aba, fg_color="transparent")
        painel.pack(fill="both", expand=True, padx=15, pady=10)
        painel.grid_columnconfigure(1, weight=1)
        return painel

    def criar_opcao(self, p, titulo, variavel, valores, linha, command=None):
        ctk.CTkLabel(p, text=titulo).grid(row=linha, column=0, padx=10, pady=10, sticky="w")
        opcao = ctk.CTkOptionMenu(p, variable=variavel, values=valores, command=command)
        opcao.grid(row=linha, column=1, padx=10, pady=8, sticky='ew')
        return opcao

    def nota(self, p, texto, linha):
        lbl = ctk.CTkLabel(p, text=texto, text_color='gray', anchor='w', justify='left', wraplength=700)
        lbl.grid(row=linha, column=0, columnspan=3, padx=10, pady=5, sticky='ew')
        return lbl

    def botao_execucao(self, p, texto, linha, funcao):
        b = ctk.CTkButton(p, text=texto, height=42, font=('Arial', 15, 'bold'), command=funcao)
        b.grid(row=linha, column=0, columnspan=3, padx=10, pady=8, sticky='ew')
        self.botoes_execucao.append(b)
        return b

    def numero(self, variavel, nome, minimo, maximo=None, inteiro=False):
        try:
            texto = variavel.get().strip()
            valor = int(texto) if inteiro else float(texto.replace(',', '.'))
        except ValueError:
            raise ValueError(f'{nome}: informe um número válido.') from None
        if not math.isfinite(valor) or valor < minimo or (maximo is not None and valor > maximo):
            faixa = f'entre {minimo} e {maximo}' if maximo is not None else f'maior ou igual a {minimo}'
            raise ValueError(f'{nome} deve ser {faixa}.')
        return str(valor)

    def caminho_saida(self, variavel):
        texto = variavel.get().strip()
        if not texto:
            raise ValueError('Informe uma pasta de saída.')
        p = self.resolver_caminho(texto)
        if p.exists() and not p.is_dir():
            raise ValueError('A saída deve ser uma pasta, não um arquivo.')
        return str(p)

    #Aba DICOM
    def criar_aba_dicom(self):

        painel = ctk.CTkScrollableFrame(
            self.aba_dicom,
            fg_color="transparent"
        )

        painel.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        painel.grid_columnconfigure(1, weight=1)

        # Variáveis
        self.dicom_pasta = tk.StringVar()
        self.dicom_sigma = tk.StringVar(value="1.0")
        self.dicom_limiar = tk.StringVar(value="300.0")
        self.dicom_passo = tk.StringVar(value="1")
        self.dicom_iteracoes = tk.StringVar(value="300")
        self.dicom_saida = tk.StringVar(
            value="saídas/dicom"
        )
        self.dicom_blender = tk.BooleanVar(value=True)

        # Entrada DICOM
        self.criar_secao(
            painel,
            "Entrada DICOM",
            0
        )

        self.criar_campo_pasta(
            painel,
            "Pasta DICOM:",
            self.dicom_pasta,
            1
        )

        # Segmentação volumétrica
        self.criar_secao(
            painel,
            "Segmentação volumétrica",
            2
        )

        self.criar_campo(
            painel,
            "Sigma gaussiano:",
            self.dicom_sigma,
            3
        )

        self.criar_campo(
            painel,
            "Limiar (HU):",
            self.dicom_limiar,
            4
        )

        #Reconstrução
        self.criar_secao(
            painel,
            "Reconstrução da malha",
            5
        )

        ctk.CTkLabel(
            painel,
            text="Passo do Marching Cubes:"
        ).grid(
            row=6,
            column=0,
            padx=10,
            pady=10,
            sticky="w"
        )

        # Desabilitado até o pipeline aceitar --passo
        ctk.CTkOptionMenu(
            painel,
            values=["1", "2", "3", "4", "5"],
            variable=self.dicom_passo,
            state="disabled"
        ).grid(
            row=6,
            column=1,
            padx=10,
            pady=10,
            sticky="ew"
        )

        ctk.CTkLabel(
            painel,
            text="Fixo na versão atual",
            text_color="gray",
            font=("Arial", 11)
        ).grid(
            row=6,
            column=2,
            padx=10
        )

        self.criar_campo(
            painel,
            "Iterações de suavização:",
            self.dicom_iteracoes,
            7
        )

        # Exportação
        self.criar_secao(
            painel,
            "Exportação",
            8
        )

        self.criar_campo_pasta(
            painel,
            "Pasta de saída:",
            self.dicom_saida,
            9
        )

        ctk.CTkCheckBox(
            painel,
            text="Abrir automaticamente no Blender",
            variable=self.dicom_blender
        ).grid(
            row=10,
            column=0,
            columnspan=3,
            padx=10,
            pady=20,
            sticky="w"
        )

        #Botão de execução
        self.botao_dicom = ctk.CTkButton(
            painel,
            text="Gerar modelo 3D",
            height=45,
            font=("Arial", 16, "bold"),
            command=self.executar_dicom
        )

        self.botao_dicom.grid(
            row=11,
            column=0,
            columnspan=3,
            padx=10,
            pady=15,
            sticky="ew"
        )

        self.botoes_execucao.append(self.botao_dicom)

    #Execução DICOM
    def executar_dicom(self):

        if self.processando:
            return

        try:

            #Leitura dos parâmetros
            pasta_texto = self.dicom_pasta.get().strip()
            saida_texto = self.dicom_saida.get().strip()

            sigma = float(self.dicom_sigma.get())
            limiar = float(self.dicom_limiar.get())
            iteracoes = int(self.dicom_iteracoes.get())

            blender = self.dicom_blender.get()

            # Validação
            if not pasta_texto:
                raise ValueError(
                    "Selecione uma pasta DICOM."
                )

            pasta = self.resolver_caminho(pasta_texto)

            if not pasta.is_dir():
                raise ValueError(
                    "Selecione uma pasta DICOM válida."
                )

            if not 0 <= sigma <= 5:
                raise ValueError(
                    "Sigma deve estar entre 0 e 5."
                )

            if not -1000 <= limiar <= 3000:
                raise ValueError(
                    "Limiar deve estar entre -1000 e 3000 HU."
                )

            if not 0 <= iteracoes <= 1000:
                raise ValueError(
                    "Iterações devem estar entre 0 e 1000."
                )

            if not saida_texto:
                raise ValueError(
                    "Informe uma pasta de saída."
                )

            saida = self.resolver_caminho(saida_texto)

            #Caminho do principal.py
            principal = (
                RAIZ_PROJETO
                / "src"
                / "modelo3d"
                / "principal.py"
            )

            #Montagem do comando
            comando = [
                sys.executable,
                "-u",
                str(principal),
                "dicom",
                "--pasta", str(pasta),
                "--sigma", str(sigma),
                "--limiar", str(limiar),
                "--iteracoes", str(iteracoes),
                "--saida", str(saida)
            ]

            #Abre Blender
            if blender:
                comando.append("--blender")

            # Inicia o pipeline
            self.iniciar_processamento(
                comando,
                "Reconstrução DICOM"
            )

        except ValueError as erro:

            messagebox.showerror(
                "Parâmetros inválidos",
                str(erro)
            )

    #Painel de logs
    def criar_painel_logs(self):

        painel = ctk.CTkFrame(
            self,
            corner_radius=12
        )

        painel.pack(
            fill="x",
            padx=25,
            pady=(0, 20)
        )

        cabecalho = ctk.CTkFrame(
            painel,
            fg_color="transparent"
        )

        cabecalho.pack(
            fill="x",
            padx=15,
            pady=(10, 5)
        )

        ctk.CTkLabel(
            cabecalho,
            text="Console de processamento",
            font=("Arial", 16, "bold")
        ).pack(side="left")

        ctk.CTkButton(
            cabecalho,
            text="Limpar",
            width=80,
            command=self.limpar_logs
        ).pack(side="right")

        # Console
        self.console = ctk.CTkTextbox(
            painel,
            height=160,
            font=("Consolas", 12),
            fg_color=("#e5e5e5", "#151515"),
            wrap="word"
        )

        self.console.pack(
            fill="x",
            padx=15,
            pady=5
        )

        self.console.configure(state="disabled")

        # Barra de processamento
        self.barra_progresso = ctk.CTkProgressBar(
            painel,
            mode="indeterminate"
        )

        self.barra_progresso.pack(
            fill="x",
            padx=15,
            pady=(10, 5)
        )

        self.barra_progresso.set(0)

        # Status
        self.status = ctk.CTkLabel(
            painel,
            text="Aguardando execução...",
            text_color="gray",
            font=("Arial", 12)
        )

        self.status.pack(pady=(0, 10))

    def escrever_log(self, mensagem):

        self.console.configure(state="normal")

        self.console.insert("end", mensagem)

        self.console.see("end")

        self.console.configure(state="disabled")

    def limpar_logs(self):

        self.console.configure(state="normal")

        self.console.delete("1.0", "end")

        self.console.configure(state="disabled")

    def iniciar_processamento(self, comando, titulo):

        if self.processando:
            return

        if not Path(comando[2]).is_file():
            messagebox.showerror("Arquivo não encontrado", comando[2])
            return

        self.processando = True

        self.limpar_logs()

        #Bloqueia os botões de todas as abas durante a execução
        for botao in self.botoes_execucao:
            botao.configure(state="disabled")

        self.status.configure(
            text=f"{titulo} em andamento...",
            text_color="#60A5FA"
        )

        self.barra_progresso.start()

        self.escrever_log(
            "=" * 55 + "\n"
        )

        self.escrever_log(
            titulo.upper() + "\n"
        )

        self.escrever_log(
            "=" * 55 + "\n\n"
        )

        self.escrever_log(subprocess.list2cmdline(comando) + "\n\n")

        #Executa em uma thread separada
        threading.Thread(
            target=self.executar_processo,
            args=(comando,),
            daemon=True
        ).start()

    def executar_processo(self, comando):

        caminho_log = None
        try:

            #Preserva as variáveis do rodar.bat,
            #incluindo a localização do Octave
            ambiente = os.environ.copy()

            ambiente["PYTHONUNBUFFERED"] = "1"
            ambiente["PYTHONIOENCODING"] = "utf-8"
            ambiente["PYTHONUTF8"] = "1"

            ambiente["PYTHONPATH"] = os.pathsep.join(
                filter(
                    None,
                    [
                        str(RAIZ_PROJETO / "src"),
                        ambiente.get("PYTHONPATH")
                    ]
                )
            )

            #Arquivo temporário evita que o Blender mantenha o pipe aberto
            with tempfile.NamedTemporaryFile(
                prefix="modelo3d_", suffix=".log", delete=False
            ) as log:
                caminho_log = log.name
                processo = subprocess.Popen(
                    comando,
                    cwd=str(RAIZ_PROJETO),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=ambiente
                )

                #Recebe os logs do pipeline
                with open(caminho_log, "r", encoding="utf-8", errors="replace") as saida_processo:
                    while True:
                        texto = saida_processo.read()
                        if texto:
                            self.fila_logs.put(("log", texto))
                        if processo.poll() is not None:
                            restante = saida_processo.read()
                            if restante:
                                self.fila_logs.put(("log", restante))
                            break
                        time.sleep(0.15)

                codigo = processo.wait()

            self.fila_logs.put(
                ("fim", codigo)
            )

        except Exception as erro:

            self.fila_logs.put(
                ("log", f"\nErro: {erro}\n")
            )

            self.fila_logs.put(
                ("fim", 1)
            )

        finally:
            if caminho_log:
                try:
                    os.unlink(caminho_log)
                except OSError:
                    pass

    #Atualização da interface
    def atualizar_logs(self):

        try:

            # Limita o trabalho por atualização
            # para manter a interface responsiva
            for _ in range(200):

                tipo, conteudo = (
                    self.fila_logs.get_nowait()
                )

                if tipo == "log":

                    self.escrever_log(conteudo)

                elif tipo == "fim":

                    self.finalizar_processamento(
                        conteudo
                    )

        except queue.Empty:
            pass

        self.after(100, self.atualizar_logs)

    def finalizar_processamento(self, codigo):

        self.processando = False

        self.barra_progresso.stop()

        for botao in self.botoes_execucao:
            botao.configure(state="normal")

        self.atualizar_imagem()

        if codigo == 0:

            self.barra_progresso.set(1)

            self.status.configure(
                text="Execução encerrada sem erro fatal.",
                text_color="#22C55E"
            )

            self.escrever_log(
                "\nExecução encerrada (código 0). Confira os resultados.\n"
            )

            messagebox.showinfo(
                "Processamento concluído",
                "Execução encerrada sem erro fatal.\n"
                "Confira os resultados e eventuais avisos no console."
            )

        else:

            self.barra_progresso.set(0)

            self.status.configure(
                text="Erro durante o processamento.",
                text_color="#EF4444"
            )

            self.escrever_log(
                f"\nProcessamento encerrado "
                f"com código {codigo}.\n"
            )

            messagebox.showerror(
                "Erro de processamento",
                "Ocorreu um erro durante a execução.\n"
                "Confira as informações no console."
            )

    #Aba imagem 2D
    def criar_aba_imagem(self):
        p = self.painel(self.aba_imagem)
        self.img_entrada = tk.StringVar(value='Arquivo local')
        self.img_arquivo = tk.StringVar()
        self.img_id = tk.StringVar()
        self.img_metodo = tk.StringVar(value='Otsu')
        self.img_sigma = tk.StringVar(value='1.0')
        self.img_margem = tk.StringVar(value='12')
        self.img_gc = tk.StringVar(value='5')
        self.img_abertura = tk.StringVar(value='7')
        self.img_modo = tk.StringVar(value='extrusao')
        self.img_espessura = tk.StringVar(value='20')
        self.img_altura = tk.StringVar(value='1.0')
        self.img_iteracoes = tk.StringVar(value='300')
        self.img_saida = tk.StringVar(value='saídas/imagem')
        self.criar_secao(p, 'Entrada da imagem', 0)
        self.criar_opcao(p, 'Origem:', self.img_entrada, ['Arquivo local', 'ID COCO'], 1, self.atualizar_imagem)
        self.campo_arquivo = self.criar_campo(p, 'Arquivo de imagem:', self.img_arquivo, 2)
        self.botao_arquivo = ctk.CTkButton(p, text='Procurar', width=100, command=lambda: self.selecionar_arquivo(self.img_arquivo))
        self.botao_arquivo.grid(row=2, column=2, padx=10, pady=8)
        self.campo_id = self.criar_campo(p, 'ID da anotação COCO:', self.img_id, 3)
        self.criar_secao(p, 'Segmentação 2D', 4)
        self.criar_opcao(p, 'Método:', self.img_metodo, ['Otsu', 'GrabCut'], 5, self.trocar_metodo)
        self.campo_sigma = self.criar_campo(p, 'Sigma gaussiano:', self.img_sigma, 6)
        self.campo_margem = self.criar_campo(p, 'Margem GrabCut (px):', self.img_margem, 7)
        self.campo_gc = self.criar_campo(p, 'Iterações GrabCut:', self.img_gc, 8)
        self.campo_abertura = self.criar_campo(p, 'Abertura morfológica:', self.img_abertura, 9)
        self.nota(p, 'GrabCut: use 0 para desligar a abertura ou um inteiro ímpar a partir de 3.', 10)
        self.criar_secao(p, 'Reconstrução do pseudovolume', 11)
        self.criar_opcao(p, 'Modo:', self.img_modo, ['extrusao', 'inflacao'], 12, self.atualizar_imagem)
        self.campo_esp = self.criar_campo(p, 'Espessura (fatias):', self.img_espessura, 13)
        self.campo_altura = self.criar_campo(p, 'Fator de altura:', self.img_altura, 14)
        self.campo_iter = self.criar_campo(p, 'Iterações de suavização:', self.img_iteracoes, 15)
        self.criar_secao(p, 'Exportação', 16)
        self.campo_saida_img, self.botao_saida_img = self.criar_campo_pasta(p, 'Pasta de saída:', self.img_saida, 17)
        self.nota_img = self.nota(p, '', 18)
        self.botao_previa = self.botao_execucao(p, 'Pré-visualizar máscara 2D (GrabCut)', 19, lambda: self.executar_imagem(False))
        self.botao_imagem = self.botao_execucao(p, 'Gerar modelo 3D', 20, lambda: self.executar_imagem(True))
        self.atualizar_imagem()

    def trocar_metodo(self, _=None):
        if self.img_metodo.get() == 'GrabCut':
            self.img_modo.set('inflacao')
            self.img_altura.set('0.8')
        else:
            self.img_modo.set('extrusao')
            self.img_altura.set('1.0')
        self.atualizar_imagem()

    def atualizar_imagem(self, _=None):
        local = self.img_entrada.get() == 'Arquivo local'
        gc = self.img_metodo.get() == 'GrabCut'
        extrusao = self.img_modo.get() == 'extrusao'
        for w, ativo in [(self.campo_arquivo, local), (self.botao_arquivo, local), (self.campo_id, not local), (self.campo_sigma, not gc), (self.campo_margem, gc), (self.campo_gc, gc), (self.campo_abertura, gc), (self.campo_esp, extrusao), (self.campo_altura, not extrusao), (self.campo_iter, not gc), (self.campo_saida_img, not gc), (self.botao_saida_img, not gc)]:
            w.configure(state='normal' if ativo else 'disabled')
        self.botao_previa.configure(state='normal' if gc and not self.processando else 'disabled')
        self.nota_img.configure(text=('GrabCut utiliza os padrões internos do script para saída e suavização. A geração 3D abre o Blender; a prévia pode abrir uma janela separada.' if gc else 'O pipeline Otsu utiliza a abertura do Blender configurada no código atual. A CLI não oferece uma opção para desativá-la.'))

    #Execução da imagem 2D e prévia GrabCut
    def executar_imagem(self, gerar_3d):
        if self.processando:
            return
        try:
            gc = self.img_metodo.get() == 'GrabCut'
            if not gerar_3d and not gc:
                raise ValueError('A prévia está disponível apenas no GrabCut.')
            args = [] if gc else ['imagem']
            if self.img_entrada.get() == 'Arquivo local':
                texto = self.img_arquivo.get().strip()
                if not texto or not self.resolver_caminho(texto).is_file():
                    raise ValueError('Selecione um arquivo de imagem válido.')
                args += ['--imagem', str(self.resolver_caminho(texto))]
            else:
                args += ['--id-coco', self.numero(self.img_id, 'ID COCO', 1, inteiro=True)]
            if gc:
                abertura = int(self.numero(self.img_abertura, 'Abertura', 0, inteiro=True))
                if abertura != 0 and (abertura < 3 or abertura % 2 == 0):
                    raise ValueError('A abertura deve ser 0 ou um número ímpar a partir de 3.')
                args += ['--margem', self.numero(self.img_margem, 'Margem', 1, 50, True), '--iteracoes-gc', self.numero(self.img_gc, 'Iterações GrabCut', 1, 15, True), '--abertura', str(abertura)]
            else:
                args += ['--sigma', self.numero(self.img_sigma, 'Sigma', 0, 5), '--iteracoes', self.numero(self.img_iteracoes, 'Suavização', 0, 1000, True), '--saida', self.caminho_saida(self.img_saida)]
            if gerar_3d:
                modo = self.img_modo.get()
                args += ['--modo', modo]
                if modo == 'extrusao':
                    args += ['--espessura', self.numero(self.img_espessura, 'Espessura', 1, inteiro=True)]
                else:
                    args += ['--fator-altura', self.numero(self.img_altura, 'Fator de altura', 0.2, 2.0)]
                if gc:
                    args.append('--gerar-3d')
            script = RAIZ_PROJETO / 'testes' / 'teste_grabcut.py' if gc else SRC / 'principal.py'
            titulo = ('Reconstrução 2D' if gerar_3d else 'Prévia da máscara') + (' — GrabCut' if gc else ' — Otsu')
            self.iniciar_processamento([sys.executable, "-u", str(script), *args], titulo)
        except (ValueError, OSError) as erro:
            messagebox.showerror('Parâmetros inválidos', str(erro))

    #Aba processamento lote
    def criar_aba_lote(self):
        p = self.painel(self.aba_lote)
        self.lote_quantidade = tk.StringVar(value='10')
        self.lote_sigma = tk.StringVar(value='1.0')
        self.lote_espessura = tk.StringVar(value='20')
        self.lote_altura = tk.StringVar(value='1.0')
        self.lote_iteracoes = tk.StringVar(value='300')
        self.lote_saida = tk.StringVar(value='saídas/lote_coco')
        self.criar_secao(p, 'Seleção automática — MS COCO', 0)
        self.criar_campo(p, 'Quantidade de objetos:', self.lote_quantidade, 1)
        self.criar_campo(p, 'Sigma gaussiano:', self.lote_sigma, 2)
        self.criar_secao(p, 'Reconstrução', 3)
        self.nota(p, 'A versão atual não possui seletor de modo na CLI; o script controla os métodos executados.', 4)
        self.criar_campo(p, 'Espessura da extrusão:', self.lote_espessura, 5)
        self.criar_campo(p, 'Fator de altura da inflação:', self.lote_altura, 6)
        self.criar_campo(p, 'Iterações de suavização:', self.lote_iteracoes, 7)
        self.criar_secao(p, 'Exportação', 8)
        self.criar_campo_pasta(p, 'Pasta de saída:', self.lote_saida, 9)
        self.nota(p, 'O script salva os modelos e o CSV de métricas. Confira também a coluna de erros do CSV.', 10)
        self.botao_lote = self.botao_execucao(p, 'Executar lote', 11, self.executar_lote)

    #Execução do lote COCO
    def executar_lote(self):
        if self.processando:
            return
        try:
            args = ['--quantidade', self.numero(self.lote_quantidade, 'Quantidade', 1, 50, True), '--sigma', self.numero(self.lote_sigma, 'Sigma', 0, 5), '--espessura', self.numero(self.lote_espessura, 'Espessura', 1, inteiro=True), '--fator-altura', self.numero(self.lote_altura, 'Fator de altura', 0.2, 2.0), '--iteracoes', self.numero(self.lote_iteracoes, 'Suavização', 0, 1000, True), '--saida', self.caminho_saida(self.lote_saida)]
            self.iniciar_processamento([sys.executable, '-u', str(SRC / 'executar_lote.py'), *args], 'Processamento em lote')
        except (ValueError, OSError) as erro:
            messagebox.showerror('Parâmetros inválidos', str(erro))

    #Fechar a interface
    
    def fechar_interface(self):

        if self.processando:

            messagebox.showwarning(
                "Processamento em andamento",
                "Aguarde o processamento terminar "
                "antes de fechar a interface."
            )

            return

        self.destroy()


#Inicialização
if __name__ == "__main__":

    aplicativo = Interface()
    aplicativo.mainloop()