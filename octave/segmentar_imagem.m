% Recebe uma imagem (colorida ou em cinza) e um valor de sigma,
% e devolve uma máscara (verdadeiro/falso) isolando o objeto principal.
function mascara = segmentar_imagem(imagem, sigma)
    pkg load image;

    if nargin < 2
        sigma = 1.0;
    end

    if ndims(imagem) == 3 && size(imagem, 3) >= 3
        mapa_cor = calcular_distancia_cor_borda(imagem);
        mascara_cor = segmentar_mapa_2d(mapa_cor, sigma);
        proporcao_cor = mean(mascara_cor(:));

        if proporcao_cor >= 0.15 && proporcao_cor <= 0.85
            mascara = mascara_cor;
            return;
        end

        % Plano B automático: tenta em tons de cinza se a área parecer fora do padrão.
        mapa_cinza = converter_para_cinza(imagem);
        mascara_cinza = segmentar_mapa_2d(mapa_cinza, sigma);
        proporcao_cinza = mean(mascara_cinza(:));

        if abs(proporcao_cinza - 0.5) < abs(proporcao_cor - 0.5)
            mascara = mascara_cinza;
        else
            mascara = mascara_cor;
        end
    else
        mascara = segmentar_mapa_2d(imagem, sigma);
    end
endfunction


% Executa o pipeline 2D padrão sobre um mapa de intensidade (cor ou cinza).
function mascara = segmentar_mapa_2d(mapa, sigma)
    mapa_normalizado = normalizar_intensidade(mapa);
    mapa_suavizado = aplicar_filtro_gaussiano(mapa_normalizado, sigma);

    limiar = graythresh(mapa_suavizado);
    mascara_inicial = mapa_suavizado >= limiar;
    mascara_corrigida = corrigir_inversao_pelo_fundo(mascara_inicial);

    bloco_fechamento = ones(3, 3);
    mascara_fechada = imclose(mascara_corrigida, bloco_fechamento);
    mascara_preenchida = imfill(mascara_fechada, "holes");

    mascara = manter_maior_regiao(mascara_preenchida);
endfunction


% Calcula a distância euclidiana em RGB de cada pixel até a cor mediana das bordas.
% Pixels com cor parecida com a borda ficam escuros; cores diferentes ficam claras.
function mapa_distancia = calcular_distancia_cor_borda(imagem)
    img_rgb = double(imagem(:, :, 1:3));

    borda_cima = reshape(img_rgb(1, :, :), [], 3);
    borda_baixo = reshape(img_rgb(end, :, :), [], 3);
    borda_esquerda = reshape(img_rgb(:, 1, :), [], 3);
    borda_direita = reshape(img_rgb(:, end, :), [], 3);

    pixels_borda = [borda_cima; borda_baixo; borda_esquerda; borda_direita];
    cor_fundo = reshape(median(pixels_borda, 1), 1, 1, 3);

    diferenca = img_rgb - cor_fundo;
    mapa_distancia = sqrt(sum(diferenca .^ 2, 3));
endfunction


% Transforma a imagem colorida (RGB) em tons de cinza.
% Se já estiver em tons de cinza, apenas devolve como está.
function imagem_cinza = converter_para_cinza(imagem)
    if ndims(imagem) == 3
        imagem_cinza = rgb2gray(imagem(:, :, 1:3));
    else
        imagem_cinza = imagem;
    end
endfunction


% Coloca todos os valores dos pixels na escala de 0 até 1.
function imagem_normalizada = normalizar_intensidade(mapa)
    mapa_decimal = double(mapa);
    menor_valor = min(mapa_decimal(:));
    maior_valor = max(mapa_decimal(:));

    if maior_valor == menor_valor
        imagem_normalizada = zeros(size(mapa_decimal));
        return;
    end

    imagem_normalizada = (mapa_decimal - menor_valor) / (maior_valor - menor_valor);
endfunction


% Borra levemente o mapa para reduzir ruídos antes de separar o objeto.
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
function maior_mascara = manter_maior_regiao(mascara_entrada)
    [mapa_regioes, quantidade_regioes] = bwlabel(mascara_entrada);

    if quantidade_regioes == 0
        maior_mascara = false(size(mascara_entrada));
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