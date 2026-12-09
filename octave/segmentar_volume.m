function mascara = segmentar_volume(volume, sigma, limiar)
  pkg load image;

  %Valores padrão
  if nargin < 2
    sigma = 1.0;
  endif

  if nargin < 3
    limiar = 300;
  endif

  %Validação do volume
  if ndims(volume) != 3
    error("O volume deve ser tridimensional.");
  endif

  if sigma < 0
    error("Sigma não pode ser negativo.");
  endif

  volume = single(volume);

  %Filtro Gaussiano
  if sigma > 0
    raio = ceil(3 * sigma);
    x = -raio:raio;

    g = exp(-(x .^ 2) / (2 * sigma ^ 2));
    g = single(g / sum(g));

    %Convolução nos três eixos
    filtrado = convn(volume, reshape(g, [], 1, 1), "same");
    filtrado = convn(filtrado, reshape(g, 1, [], 1), "same");
    filtrado = convn(filtrado, reshape(g, 1, 1, []), "same");

  else
    filtrado = volume;
    
  endif

  %Limiarização
  mascara = filtrado >= limiar;
  clear filtrado volume;

  %Fechamento morfologico 
  elemento = strel("hypercube", 3, 3);
  mascara = imclose(mascara, elemento);

  %Componentes conectados
  [rotulos, quantidade] = bwlabeln(mascara, 26);

  if quantidade == 0
    mascara = false(size(mascara));
    return;
  endif

  %Conta os voxels de cada componente
  contagem = accumarray(rotulos(rotulos > 0), 1, [quantidade, 1]);

  %Identifica o maior componente
  [~, maior] = max(contagem);

  %Mantém somente o maior componente
  mascara = (rotulos == maior);

endfunction
