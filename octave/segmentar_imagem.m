% Recebe uma imagem (colorida ou em cinza) e um valor de sigma,
% e devolve uma máscara (verdadeiro/falso) isolando o objeto principal.
function mascara = segmentar_imagem(imagem, sigma)
    pkg load image;

    if nargin < 2
        sigma = 1.0;
    end

    imagem_cinza = converter_para_cinza(imagem);
    imagem_normalizada = normalizar_intensidade(imagem_cinza);
    imagem_suavizada = aplicar_filtro_gaussiano(imagem_normalizada, sigma);

    limiar = graythresh(imagem_suavizada);
    mascara_inicial = imagem_suavizada >= limiar;
    mascara_corrigida = corrigir_inversao_pelo_fundo(mascara_inicial);

    bloco_fechamento = ones(3, 3);
    mascara_fechada = imclose(mascara_corrigida, bloco_fechamento);

    mascara = manter_maior_regiao(mascara_fechada);
endfunction


% Transforma a imagem colorida (RGB) em tons de cinza.
% Se já estiver em tons de cinza, apenas devolve como está.
function imagem_cinza = converter_para_cinza(imagem)
    if ndims(imagem) == 3
        imagem_cinza = rgb2gray(imagem);
    else
        imagem_cinza = imagem;
    end
endfunction


% Coloca todos os valores dos pixels na escala de 0 até 1.
% Cálculo: subtrai o menor valor (o mais escuro vira 0) e divide
% pela diferença entre o maior e o menor (o mais claro vira 1).
function imagem_normalizada = normalizar_intensidade(imagem_cinza)
    imagem_decimal = double(imagem_cinza);
    menor_valor = min(imagem_decimal(:));
    maior_valor = max(imagem_decimal(:));

    if maior_valor == menor_valor
        imagem_normalizada = zeros(size(imagem_decimal));
        return;
    end

    imagem_normalizada = (imagem_decimal - menor_valor) / (maior_valor - menor_valor);
endfunction


% Borra levemente a imagem para reduzir ruídos antes de separar o objeto.
% Cálculo do tamanho da janela: 2 * teto(3 * sigma) + 1 garante um quadrado
% de lado ímpar que cobre quase toda a curva do filtro ao redor de cada pixel.
function imagem_suavizada = aplicar_filtro_gaussiano(imagem_normalizada, sigma)
    if sigma <= 0
        imagem_suavizada = imagem_normalizada;
        return;
    end

    tamanho_janela = 2 * ceil(3 * sigma) + 1;
    filtro = fspecial("gaussian", tamanho_janela, sigma);
    imagem_suavizada = imfilter(imagem_normalizada, filtro, "replicate");
endfunction


% Verifica se o fundo ficou pintado de branco e inverte a máscara se precisar.
% Cálculo: junta os pixels das 4 bordas da foto e tira a média (0 = tudo preto,
% 1 = tudo branco). Se a média passar de 0.5, mais da metade da borda está
% branca, indicando que o fundo foi selecionado no lugar do objeto.
function mascara_corrigida = corrigir_inversao_pelo_fundo(mascara)
    borda_cima = mascara(1, :);
    borda_baixo = mascara(end, :);
    borda_esquerda = mascara(:, 1);
    borda_direita = mascara(:, end);

    pixels_da_borda = [borda_cima(:); borda_baixo(:); borda_esquerda(:); borda_direita(:)];
    proporcao_branca_na_borda = mean(pixels_da_borda);

    if proporcao_branca_na_borda > 0.5
        mascara_corrigida = ~mascara;
    else
        mascara_corrigida = mascara;
    end
endfunction


% Procura todos os grupos de pixels brancos conectados e fica só com o maior.
% Isso apaga pontinhos e sujeiras soltas ao redor do objeto.
function maior_mascara = manter_maior_regiao(mascara_fechada)
    [mapa_regioes, quantidade_regioes] = bwlabel(mascara_fechada);

    if quantidade_regioes == 0
        maior_mascara = false(size(mascara_fechada));
        return;
    end

    maior_tamanho = 0;
    numero_maior_regiao = 1;

    for numero_atual = 1:quantidade_regioes
        tamanho_atual = sum(mapa_regioes(:) == numero_atual);
        if tamanho_atual > maior_tamanho
            maior_tamanho = tamanho_atual;
            numero_maior_regiao = numero_atual;
        end
    end

    maior_mascara = (mapa_regioes == numero_maior_regiao);
endfunction