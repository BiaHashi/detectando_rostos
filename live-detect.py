# Importa o OpenCV, que permite trabalhar com imagens e vídeos.
# Neste código, será utilizado para detectar rostos pela webcam.
import cv2


# Carrega um classificador de rostos previamente treinado.
# CascadeClassifier = classificador em cascata.
# O arquivo XML contém as informações utilizadas para reconhecer rostos.
# frontalface indica que o classificador detecta rostos vistos de frente.
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")


# Liga a câmera de número 0 (normalmente a webcam principal).
# A variável vid armazena o objeto responsável pela captura de vídeo.
vid = cv2.VideoCapture(0)


# Repete o programa continuamente até mandarmos parar.
while True:

    # Captura uma imagem da câmera.
    # ret = indica se a captura funcionou (True ou False).
    # frame = armazena a imagem capturada.
    ret,frame = vid.read()


    # Converte a imagem colorida para escala de cinza.
    # cvtColor significa "Convert Color" (converter cor).
    # COLOR_BGR2GRAY = converte de BGR para escala de cinza.
    # Isso reduz a quantidade de informações que precisam ser analisadas.
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)


    # Envia a imagem em escala de cinza para o classificador analisar.
    # detectMultiScale() procura rostos de diferentes tamanhos na imagem.
    # gray = imagem que será analisada.
    # 1.1 = fator de escala utilizado durante a procura dos rostos.
    # A imagem é reduzida em aproximadamente 9% a cada etapa.
    # 5 = quantidade mínima de retângulos vizinhos para aceitar uma detecção.
    # A variável faces armazena as posições e dimensões dos rostos encontrados.
    faces = face_cascade.detectMultiScale(gray,1.1,5)


    # Percorre todos os rostos encontrados na imagem.
    # Cada rosto detectado possui quatro informações:
    # x = posição horizontal do canto superior esquerdo.
    # y = posição vertical do canto superior esquerdo.
    # w = width (largura do rosto detectado).
    # h = height (altura do rosto detectado).
    for (x,y,w,h) in faces:

        # Desenha um retângulo ao redor do rosto detectado.
        # frame = imagem na qual o retângulo será desenhado.
        # (x,y) = coordenadas do canto superior esquerdo.
        # (x+w,y+h) = coordenadas do canto inferior direito.
        # (25,85,5) = cor do retângulo no formato BGR.
        # 2 = espessura das linhas do retângulo em pixels.
        cv2.rectangle(frame,(x,y),(x+w,y+h),(25,85,5),2)


    # Exibe a imagem em uma janela chamada "Frame".
    # A imagem apresenta os retângulos sobre os rostos detectados.
    cv2.imshow("Frame",frame)


    # Aguarda pelo menos 25 milissegundos, se nenhuma tecla for pressionada.
    # 32 = código correspondente à tecla Espaço.
    if cv2.waitKey(25) == 32:

        # Encerra o laço de repetição.
        break


# Desliga e libera a câmera.
vid.release()

# Fecha todas as janelas abertas pelo OpenCV.
cv2.destroyAllWindows()