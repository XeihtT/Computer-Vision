from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QDialog
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QFile, QTimer
from PySide6.QtGui import QPainter, QImage
from PySide6.QtGui import QIcon # O PyQt5 según uses
from itertools import combinations
from shapely.geometry import box
import cv2 
import numpy as np
import sys
import os
import copy
import json
import itertools

WIDTH = 640
HEIGHT = 480

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        #Inicializamos los diálogos de la clase
        self.initDialogs()

        # self.capturer = cv2.VideoCapture(0)
        # self.colorImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # self.destColorImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        # self.grayImage = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        # self.destGrayImage = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

        # self.imagesToShow = []

        # self.ui.captureButton.clicked.connect(self.changeCaptureButton)  
        # self.ui.colorButton.clicked.connect(self.changeColorButton)

        self.connectButtons()

        #Matriz de permutaciones, usada para las correspondencias
        self.permutation_matrix = list(itertools.permutations([0, 1, 2]))
        self.best_perm = -1 #Indexa self.permutation_matrix apuntando al elemento que maximiza la similitud

        self.imagesToShow = []
        self.data = None #Los datos del JSON, inicializados a None
        self.newData = False
        self.reproducing = False #Variable de control para saber si estamos reproduciendo el video, necesaria para el toggle 
        #de los iconos pause/continue del botón
        self.currentFrameIndex = 0
        self.lastFrameIndex = -1 #Iniciamos el indice del ultimo frame mostrado a -1, asi no actualizamos siempre lo mismo
        self.differentCamera = False

        self.cameras = { #Valores iniciales de las camaras
            "left" : "camera1",
            "right" : "camera1"
        }

        self.period = 50 #Periodo por defecto de la interfaz
        self.detectOcclusions = False

        #Imagenes para procesamiento (cálculo de descriptores, comparaciones, etc)        
        self.leftImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.rightImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8) 

        #Imagenes para visualizacion (dibujo de las bounding boxes, etc)
        self.leftImageVisualization = copy.deepcopy(self.leftImage)
        self.rightImageVisualization = copy.deepcopy(self.rightImage)

        #Listas de personas de ambas imágenes
        self.leftImageData = []
        self.rightImageData = []

        #Variable de control para llevar la cuenta de si ambos lados (ambas imágenes) están actualizadas respecto al frame actual. P ej,
        #si paso del frame 4 al 5, como las iteraciones del bucle del método updateClassImages() van de lado en lado, puede que actualice
        #primero la imagen de la izquierda pero que la de la derecha siga siendo la del frame anterior. Cuando ambos valores de esta variable
        #son True entonces es porque las imágenes están al día respecto al frame actual. Se vuelve a poner a [False, False] cada vez que hay
        #un cambio de frame.
        self.sideChecker = [False, False]

        #Información de las personas de ambas imágenes
        #Es un diccionario donde la clave es la persona y el valor
        #es la lista de histogramas de sus respectivos puntos principales
        self.leftPeopleData = {}
        self.rightPeopleData = {}

        #Datos de las personas (punto principal+descriptor)

        self.timerCompute = QTimer()
        self.timerCompute.setInterval(self.period) #Le pongo el mismo periodo que al timerFrame 
        self.timerCompute.timeout.connect(self.compute)
        self.timerCompute.start()

        self.timerFrame = QTimer()
        self.timerFrame.setInterval(self.period) #Usamos el periodo leido de la interfaz (inicialmente 50ms)
        self.timerFrame.timeout.connect(self.updateFrame)
        #Este no lo empezamos ahora sino cuando el usuario de click al botón de pausa

        self.ui.show()
        self.resize(self.ui.geometry().width(), self.ui.geometry().height())

    def compute(self):

        self.imagesToShow = [] #Limpiamos el contenido de imagesToShow

        if self.data is not None:
            self.updateClassImages() #Si hay datos cargados desde un JSON actualizamos las imágenes de la clase de acuerdo
            #a lo que diga el JSON

        #Introducimos las imágenes junto con el frame correspondiente
        self.imagesToShow.append((self.leftImageVisualization, self.ui.leftImageFrame))
        self.imagesToShow.append((self.rightImageVisualization, self.ui.rightImageFrame))

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        for img, uiElem in self.imagesToShow:
            pSrcImage = uiElem.geometry()
            if len(img.shape)==3 and img.shape[2]==3:
                image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            image = cv2.resize(image, ((pSrcImage.width()//4)*4, pSrcImage.height()))
            image = QImage(image, (pSrcImage.width()//4)*4, pSrcImage.height(), QImage.Format_RGB888)
            painter.drawImage(pSrcImage.x(), pSrcImage.y(), image)
        painter.end()


    #Inicia todos los diálogos de la clase (para que el init no sea tan grande)
    def initDialogs(self):
        # Cargar el archivo UI correspondiente a la ventana principal
        ui_path = os.path.join(os.path.dirname(__file__),"mainwindow.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        loader = QUiLoader()
        self.ui = loader.load(ui_file, self)
        ui_file.close()

    #Conecta todos los botones de la interfaz con sus métodos correspondientes (para que el init no sea tan grande)
    def connectButtons(self):
        self.ui.occlusionCheckBox.toggled.connect(self.updateOcclusionFlag)
        self.ui.loadDataButton.clicked.connect(self.loadData)
        self.ui.periodSpinBox.editingFinished.connect(self.updatePeriod)
        self.ui.pauseButton.clicked.connect(self.togglePauseButton)
        self.ui.camComboBox1.currentTextChanged.connect(lambda text: self.cameraChanged(text, "left"))
        self.ui.camComboBox2.currentTextChanged.connect(lambda text: self.cameraChanged(text, "right"))
        self.ui.videoSlider.valueChanged.connect(self.updateCurrentFrameIndex)


    def loadData(self): #Acabado
        self.timerCompute.stop() #Mientras dure la ejecución de este método no se está ejecutando el compute ni la reproduccion del vid
        self.timerFrame.stop()

        #en este punto estamos seguros de que la cámara está libre
        self.json_file_path, _ = QFileDialog.getOpenFileName(
        self, 
        "Cargar Datos de Fichero", 
        "", 
        "Ficheros JSON (*.json)"
        )
        if self.json_file_path:
            try:
                with open(self.json_file_path, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)  # 'datos' ahora es un diccionario de Python

                if not isinstance(self.data, list):
                    print("Error: El JSON no tiene el formato de lista esperado")
                    self.data = None #Limpio el valor por si acaso
                    return #Retorno sin actualizar la interfaz porque no hay nada que actualizar
                
                #siempre que cargo un nuevo JSON actualizo la variable:
                self.newData = True

                #Si he llegado hasta aquí sin retornar es porque el JSON
                #es válido así que hago que el videoSlider tenga tanta longitud
                #como frames tenga el vídeo del JSON <- Funciona correctamente
                self.ui.videoSlider.setMinimum(0)
                self.ui.videoSlider.setMaximum(len(self.data)-1)

                #Al cargar un nuevo JSON reseteamos siempre la barra de reproducción para que empiece desde el inicio
                self.currentFrameIndex = 0 
                self.ui.videoSlider.blockSignals(True)
                self.ui.videoSlider.setValue(0)
                self.ui.videoSlider.blockSignals(False)

                self.update()
                print(f"Éxito: Se han cargado los datos desde {self.json_file_path}")

            except Exception as e:
                print(f"Error al leer el JSON: {e}")
                # Opcional: mostrar un mensaje de error al usuario
    
        self.timerCompute.start() #Reactivamos los timer
        self.timerFrame.start()

    def updateOcclusionFlag(self, val): self.detectOcclusions = val

    def updatePeriod(self):
        self.period=self.ui.periodSpinBox.value()
        self.timerFrame.setInterval(self.period) #Actualizamos el timer y la variable de clase que almacena el periodo

    def togglePauseButton(self):
        if self.reproducing: #Estoy reproduciendo asi que tengo que poner el Icono de play
            self.ui.pauseButton.setIcon(QIcon("./play.png"))
            self.timerFrame.stop()
        else:
            self.ui.pauseButton.setIcon(QIcon("./pause.png"))
            self.timerFrame.start()
        self.reproducing = not self.reproducing
        if self.data is None:
            self.reproducing = False #Si no tengo datos cargados fuerzo a false

    def cameraChanged(self, texto, posicion): 
        self.cameras[posicion] = texto
        self.differentCamera = True

    def updateClassImages(self):
        if self.data is not None and (self.currentFrameIndex != self.lastFrameIndex or self.differentCamera or self.newData):
            frame_actual = self.data[self.currentFrameIndex] #Solo tomamos 1 frame (el que indique la variable de clase)
            self.lastFrameIndex = self.currentFrameIndex
            self.sideChecker = [False, False] #Cada vez que tomamos un frame nuevo reseteamos sideChecker.
            self.differentCamera = False

            if self.newData:
                self.newData = False

            for lado, nombre_camara in self.cameras.items():
                if nombre_camara in frame_actual:
                    datos_cam = frame_actual[nombre_camara]

                    ruta_relativa = datos_cam["file"]
                    ruta_abs = os.path.join(os.path.dirname(self.json_file_path), ruta_relativa)
                    img = cv2.imread(ruta_abs)

                    if lado == "left":
                        self.leftImage = img
                        self.leftImageData = datos_cam["people"]
                        self.sideChecker[0] = True 
                    else:
                        self.rightImage = img
                        self.rightImageData = datos_cam["people"]
                        self.sideChecker[1] = True
        
                    self.obtainDescriptors(lado)
                    if self.sideChecker[0] and self.sideChecker[1]: #Para que las llamadas de updateImageVisualization(), obtainBiggestSimilarities(), etc
                        #se hagan cuando en ambos lados se tiene la imagen correspondiente al frame actual (porque por el bucle es posible que al pasar de)
                        #un frame a otro, se tenga en un determinado momento en un lado la imagen del frame anterior y en el otro lado la imagen correspondiente
                        #al frame actual

                        left_occlusions = None
                        right_occlusions = None

                        if self.detectOcclusions:
                            left_boxes = self.obtainPeopleBoundingBoxes(self.leftImageData)
                            right_boxes = self.obtainPeopleBoundingBoxes(self.rightImageData)

                            left_occlusions = self.checkForOcclusions(left_boxes)
                            right_occlusions = self.checkForOcclusions(right_boxes)

                        best_perm = self.obtainBiggestSimilarities(left_occlusions, right_occlusions)
                        self.updateImageVisualization(best_perm, left_occlusions, right_occlusions)
                     
                else: #Este frame no tiene imagen en la camara X
                    if lado == "left":
                        self.leftImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                        self.leftImageData = []
                    else:
                        self.rightImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                        self.rightImageData = []

    # Ya debería estar correcto
    def updateImageVisualization(self, best_perm, left_occlusions, right_occlusions): 

        #Los colores van por orden: Lo que digamos que es la persona 0, tendrá de color (255, 0, 0), la 1
        #tendrá (0, 255, 0) y la 2 tendrá (0, 0, 255) en ambas vistas.
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        black = (0, 0, 0)

        leftImageCopy = copy.deepcopy(self.leftImage)
        rightImageCopy = copy.deepcopy(self.rightImage)

        if best_perm is not None: #Es posible que la permutacion devuelta sea None en caso de que no haya datos de personas
            for li, left_person in enumerate(self.leftImageData):
                # 1. Identificamos al matching
                ri = best_perm[li]
            
                # 2. Comprobamos oclusiones en AMBOS lados
                is_left_occluded = left_occlusions is not None and li in left_occlusions
                is_right_occluded = right_occlusions is not None and ri in right_occlusions

                # 3. Si alguno está ocluido, ambos se dibujan de negro
                pair_color = black if is_left_occluded or is_right_occluded else colors[li%len(colors)]

                # --- DIBUJO EN IZQUIERDA ---
                left_bbox = left_person["bounding_box"]
                cv2.rectangle(leftImageCopy, (left_bbox[0], left_bbox[1]), (left_bbox[2], left_bbox[3]), pair_color, 2)
                cv2.putText(leftImageCopy, f"ID: {li}", (left_bbox[0], left_bbox[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, pair_color, 1)
            
                # Verificamos que ese índice ri exista en la imagen de la derecha
                if ri < len(self.rightImageData):
                    right_person = self.rightImageData[ri]
                    right_bbox = right_person["bounding_box"] #extraigo la bounding box que me dice el matching
                
                    #pinto la bounding box que me dice el matching del mismo color que el de la persona de la izquierda
                    cv2.rectangle(rightImageCopy, (right_bbox[0], right_bbox[1]), (right_bbox[2], right_bbox[3]), pair_color, 2)
                    cv2.putText(rightImageCopy, f"ID: (M:{ri})", (right_bbox[0], right_bbox[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, pair_color, 1)
        
        self.rightImageVisualization = rightImageCopy
        self.leftImageVisualization = leftImageCopy

    def updateFrame(self):
        if self.data is not None and self.currentFrameIndex < len(self.data) - 1 and self.reproducing:
            # 1. Avanzamos el índice
            self.currentFrameIndex += 1
        
            # 2. MOVEMOS EL SLIDER POR CÓDIGO
            # Bloqueamos señales para que el movimiento automático no dispare 
            # eventos de usuario por error
            self.ui.videoSlider.blockSignals(True)
            self.ui.videoSlider.setValue(self.currentFrameIndex)
            self.ui.videoSlider.blockSignals(False)
        
            # 3. Dibujamos la imagen del frame actual <- no hace falta porque se actualizara en el compute
            #self.dibujarFrame(self.indice_actual)
        else:
            # Si llegamos al final, paramos el vídeo
            self.timerFrame.stop()
            self.ui.pauseButton.setIcon(QIcon("play.png"))
    
    def updateCurrentFrameIndex(self, val): 
        if self.data is not None: #Solo tiene sentido actualizar el índice si hay datos cargados
            self.currentFrameIndex=val
        else: #Si estoy intentando mover el slider pero no hay nada cargado lo fuerzo a que quede al principio
            self.ui.videoSlider.blockSignals(True)
            self.ui.videoSlider.setValue(0)
            self.ui.videoSlider.blockSignals(False)

    #Hay que decirle al método de qué lado se quieren calcular los descriptores
    def obtainDescriptors(self, side):
        targetImage = self.leftImage if side == "left" else self.rightImage
        targetImageData = self.leftImageData if side == "left" else self.rightImageData

        newDescriptors = {} #Limpiamos los datos que hubiera antes
        #Calculamos los descriptores de todas las personas de la imagen izquierda
        for i,person in enumerate(targetImageData):
            histograms = [] #Histogramas de los puntos de la persona correspondiente de la imagen
            joints = person["joints"]
            for p in sorted(joints.keys(), key=int): #ordenamos los joints para que los histogramas mantengan el mismo orden
                point = joints[p] #obtenemos el punto correspondiente indexando el diccionario joints con la clave p
                hist = self.calculateHistogram(targetImage, point[0], point[1])
                histograms.append((int(p), hist)) #La lista de histogramas es en realidad una 
                #lista de tuplas del histograma y del punto correspondiente. Se hace así
                #para poder sacar los comunes en la comparación
            newDescriptors[i] = histograms
        
        if side == "left":
            self.leftPeopleData = newDescriptors
        else:
            self.rightPeopleData = newDescriptors

    #Función para el cálculo de histograma pasando a espectro HSV
    def calculateHistogram(self, img, x, y, win_size=35):
        #Convertimos a HSV (necesario por el enunciado)
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        #Limites de coordenadas para el slice de la ventana centrada en el punto pasado por parametro
        y1, y2 = max(0, y - win_size), min(hsv_img.shape[0], y + win_size)
        x1, x2 = max(0, x - win_size), min(hsv_img.shape[1], x + win_size)

        win = hsv_img[y1:y2 , x1:x2] 
        hist = cv2.calcHist([win], [0, 1], None, [30, 30], [0, 180, 0, 256])
         
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist #Devuelvo hist
    
    #Función para calcular la métrica de similitud especificada en el enunciado entre la persona p1 de la
    #vista de la izquierda y la persona p2 de la vista de la derecha
    def calculateSimilarity(self, p1, p2):
        #Pasamos las listas de tuplas a diccionarios para poder manipular por clave usando set, y &
        #De este modo nos quedaremos con aquellos puntos (joints) presentes en ambas personas, condición
        #necesaria según el enunciado para poder comparar los histogramas
        dict1 = dict(p1)
        dict2 = dict(p2)         

        commonPoints = set(dict1.keys()) & set(dict2.keys())
        totalSimilarity = 0

        for p in sorted(commonPoints, key=int):
            h1 = dict1[p]
            h2 = dict2[p]

            similarity = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
            totalSimilarity+=similarity

        #Devuelvo la media de similitudes de todos los puntos comunes (lo que se establace en la fórmula del enunciado)
        #Pero si no hay puntos comunes devuelvo 0
        return totalSimilarity / len(commonPoints) if commonPoints else 0

    #Devuelve la fila de la tabla que consigue mayor similitud global respecto a (0, 1, 2).
    def obtainBiggestSimilarities(self, left_occlusions, right_occlusions):

        #Obtenemos IDs de lo que hay almacenado en este momento
        left_ids = list(self.leftPeopleData.keys())
        right_ids = list(self.rightPeopleData.keys())

        if not left_ids or not right_ids:
            return None
        
        best_similarity = -float('inf')
        self.best_perm = -1

        #Genero las permutaciones de la lista de personas de la derecha pero con len = el numero de personas en la lista de la izquierda
        #para asi asegurarnos de que hay correspondencia
        for idx, row in enumerate(self.permutation_matrix):
            total_similarity = 0

            for li, ri in enumerate(row):
                if li in self.leftPeopleData and ri in self.rightPeopleData: #Hay que comprobar que las personas están en las vistas
                    similarity = -1 if self.detectOcclusions and (li in left_occlusions or ri in right_occlusions) else self.calculateSimilarity(self.leftPeopleData[li], self.rightPeopleData[ri])
                    total_similarity += similarity

            #Actualizo el maximo
            if total_similarity > best_similarity:
                best_similarity = total_similarity
                self.best_perm = idx

        #Devuelvo la mejor permutacion encontrada con respecto a (0, 1, 2)
        return self.permutation_matrix[self.best_perm] if self.best_perm != -1 else (0, 1, 2)
    
    #Devuelve 2 listas, de las bounding boxes de las personas de ambas vistas (una lista por cada vista)
    #Estas bounding boxes están representadas como objetos de shapely, la librería usada para la ampliación.
    #No son las bounding boxes que se usan para la visualización
    def obtainPeopleBoundingBoxes(self, data):

        boxes = []
        for person in data:

            bbox = person["bounding_box"] 
            
            pt1 = (bbox[0], bbox[1]) 
            pt2 = (bbox[2], bbox[3])

            rect = box(pt1[0], pt1[1], pt2[0], pt2[1])
            boxes.append(rect)

        return boxes

    #Realiza la comprobación especificada en el enunciado (relativa a las áreas de los rectángulos especificados en boxes)
    #Para comprobar si hay oclusiones
    def checkForOcclusions(self, boxes):

        OCCLUSION_THRESHOLD = 0.8
        occlusions = []
        rightOcclusions = []
        
        for i, j in combinations(range(len(boxes)), 2):

            #Comprobamos el par de personas de la vista izquierda
            p1, p2 = boxes[i], boxes[j]
            inter = p1.intersection(p2).area
            
            #Comprobaciones generales de oclusiones (condición descrita en el enunciado):
            if p1.area < p2.area and inter / p1.area > OCCLUSION_THRESHOLD:
                occlusions.append(i) #La persona de índice i está siendo ocluída por la persona de índice j
            elif p2.area < p1.area and (inter / p2.area) > OCCLUSION_THRESHOLD: #el caso contrario es necesario
                occlusions.append(j)  # j ocluida por i (la otra posibilidad)

        return occlusions

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    app = QApplication(sys.argv)

    # Crear y mostrar la ventana principal
    window = MainWindow()
    window.setWindowTitle('Proyecto de Visión Artificial')
    window.show()  

    sys.exit(app.exec())
