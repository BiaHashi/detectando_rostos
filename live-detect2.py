# Importa o OpenCV, que permite trabalhar com imagens e vídeos.
# Neste código, será utilizado para detectar rostos e olhos pela webcam.
import cv2


# Carrega um classificador previamente treinado para detectar rostos.
# CascadeClassifier significa "classificador em cascata".
# O arquivo XML contém os padrões utilizados para detectar rostos.
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Carrega um classificador previamente treinado para detectar olhos.
# O arquivo XML contém os padrões utilizados para detectar olhos.
eyes_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")


# Liga a câmera de número 0 (normalmente a webcam principal).
# A variável vid armazena o objeto responsável pela captura de vídeo.
vid = cv2.VideoCapture(0)


# Repete o programa continuamente até mandarmos parar.
while True:

    # Captura uma imagem da câmera.
    # ret = indica se a captura funcionou (True ou False).
    # frame = armazena a imagem capturada.
    ret,frame = vid.read()

    # Captura uma segunda imagem da câmera.
    # ret2 = indica se a segunda captura funcionou.
    # frame2 = armazena a segunda imagem capturada.
    ret2,frame2 = vid.read()


    # Converte a primeira imagem colorida para escala de cinza.
    # cvtColor significa "Convert Color" (converter cor).
    # COLOR_BGR2GRAY = converte de BGR para escala de cinza.
    # A imagem convertida é armazenada na variável gray.
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)


    # Envia a imagem em escala de cinza para o classificador procurar rostos.
    # detectMultiScale() procura rostos de diferentes tamanhos.
    # gray = imagem que será analisada.
    # 1.1 = fator de escala utilizado durante a detecção.
    # 5 = quantidade mínima de retângulos vizinhos para aceitar a detecção.
    # faces = armazena as posições e dimensões dos rostos encontrados.
    faces = face_cascade.detectMultiScale(gray,1.1,5)

    # Envia a mesma imagem para o classificador procurar olhos.
    # Utiliza os mesmos parâmetros de escala e de vizinhança.
    # eyes = armazena as posições e dimensões dos olhos encontrados.
    eyes = eyes_cascade.detectMultiScale(gray,1.1,5)


    # Percorre todos os rostos encontrados na imagem.
    # x = posição horizontal do canto superior esquerdo.
    # y = posição vertical do canto superior esquerdo.
    # w = width (largura do rosto detectado).
    # h = height (altura do rosto detectado).
    for (x,y,w,h) in faces:

        # Desenha um retângulo ao redor de cada rosto detectado.
        # frame = imagem na qual o retângulo será desenhado.
        # (x,y) = coordenadas do canto superior esquerdo.
        # (x+w,y+h) = coordenadas do canto inferior direito.
        # (67,5,5) = cor do retângulo no formato BGR (azul escuro).
        # 2 = espessura das linhas do retângulo em pixels.
        cv2.rectangle(frame,(x,y),(x+w,y+h),(67,5,5),2)


    # Percorre todos os olhos encontrados na imagem.
    # x = posição horizontal do olho.
    # y = posição vertical do olho.
    # w = largura da região do olho detectado.
    # h = altura da região do olho detectado.
    for (x,y,w,h) in eyes:

        # Desenha um retângulo ao redor de cada olho detectado.
        # Utiliza a mesma cor e espessura dos retângulos dos rostos.
        cv2.rectangle(frame,(x,y),(x+w,y+h),(67,5,5),2)


    # Exibe a imagem em uma janela chamada "Frame".
    # A imagem contém os retângulos dos rostos e olhos detectados.
    cv2.imshow("Frame",frame)


    # Aguarda aproximadamente 25 milissegundos e verifica
    # se alguma tecla foi pressionada.
    # 32 = código correspondente à tecla Espaço.
    if cv2.waitKey(25) == 32:

        # Encerra o laço de repetição.
        break



# Desliga e libera a câmera.
# release() significa "liberar".
vid.release()

# Fecha todas as janelas abertas pelo OpenCV.
cv2.destroyAllWindows()