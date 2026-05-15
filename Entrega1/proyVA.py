from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QDialog
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QFile, QTimer
from PySide6.QtGui import QPainter, QImage
import cv2
import numpy as np
import sys
import os
import copy

WIDTH = 640
HEIGHT = 480

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        #Inicializa todos los diálogos de la clase
        self.initDialogs()

        #Variables de imagen
        self.capturer = cv2.VideoCapture(0)
        self.colorImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.destColorImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.grayImage = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        self.destGrayImage = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

        #Variables de niveles de canales
        self.levelB = 255
        self.levelG = 255
        self.levelR = 255

        #Inicialización de las listas donde metemos las imágenes a mostrar
        self.imagesToShow = []
        self.histToShow = []

        self.connectButtons()

        self.timer = QTimer()
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.compute)
        self.timer.start()

        self.ui.show()
        self.resize(self.ui.geometry().width(), self.ui.geometry().height())

    def compute(self):
        # --- PARTE 1: CAPTURA (Solo si el botón está pulsado, si no lo está, por ejemplo por estar
        # escogiendo una imagen de una ruta, no hace falta hacer todo esto, seria ineficiente) ---
        if self.ui.captureButton.isChecked():
            ret, image = self.capturer.read() #Solo leemos del capturador si el botón esta pulsado, si no, no tiene sentido
            if ret:
                self.updateClassImages(image)

        #Comprobación de seguridad antes de actualizar los canales (antes de decidir qué metemos en las listas para mostrar)
        if self.colorImage is not None:
            # Multiplicamos cada canal por el factor (0.0 a 1.0)
            # Usamos float para no perder precisión y luego volvemos a uint8
            res = self.colorImage.astype(float)
            res[:, :, 0] *= (self.levelB / 255.0)
            res[:, :, 1] *= (self.levelG / 255.0)
            res[:, :, 2] *= (self.levelR / 255.0)
        
            self.destColorImage = np.clip(res, 0, 255).astype(np.uint8)
            self.update() # Refrescar la interfaz

        # --- PARTE 2: GESTIÓN DE LA VISUALIZACIÓN (Siempre se ejecuta) ---
        # Esto permite que si cambias de "Color" a "Gris" con una imagen de archivo,
        # la pantalla se actualice al instante.
        self.imagesToShow = []
        self.srcImage = self.colorImage if self.ui.colorButton.isChecked() else self.grayImage
        self.dstImage = self.destColorImage if self.ui.colorButton.isChecked() else self.destGrayImage

        self.imagesToShow.append((self.srcImage, self.ui.imageFrameS))
        self.imagesToShow.append((self.dstImage, self.ui.imageFrameD))

        #A continuación, actualizamos la lista de histogramas
        self.histToShow = []
        
        #Pasamos los frames de los histogramas que usaremos para calcular las dimensiones de los histogramas
        srcHist = self.obtainHistImage(self.srcImage, self.ui.histFrameS)
        dstHist = self.obtainHistImage(self.dstImage, self.ui.histFrameD)

        self.histToShow.append((srcHist, self.ui.histFrameS))
        self.histToShow.append((dstHist, self.ui.histFrameD))

        # Actualizamos el dibujo
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)

        all_elems = self.imagesToShow + self.histToShow

        for img, uiElem in all_elems:

            if img is None: continue #Si por lo que sea algún elemento es nulo lo saltamos

            pSrcImage = uiElem.geometry()
            if len(img.shape)==3 and img.shape[2]==3:
                image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            image = cv2.resize(image, ((pSrcImage.width()//4)*4, pSrcImage.height()))
            image = QImage(image, (pSrcImage.width()//4)*4, pSrcImage.height(), QImage.Format_RGB888)
            painter.drawImage(pSrcImage.x(), pSrcImage.y(), image)

        painter.end()

    def changeCaptureButton(self, active):
        if active:
            self.ui.captureButton.setText('Stop Capture')
        else:
            self.ui.captureButton.setText('Start Capture')

    def changeColorButton(self, active):
        if active:
            self.ui.colorButton.setText('Gray Image')
        else:
            self.ui.colorButton.setText('Color Image')

    #Metodo auxiliar para actualizar las variables de clase que son nuestras imágenes (para no repetir código, se llama en varias ocasiones)
    def updateClassImages(self, image):
        self.colorImage = cv2.resize(image, (WIDTH, HEIGHT)) #TODO: Esto está bien?
        self.grayImage = cv2.cvtColor(self.colorImage, cv2.COLOR_BGR2GRAY)
        self.destColorImage = copy.deepcopy(self.colorImage)
        self.destGrayImage = copy.deepcopy(self.grayImage)

    #Detiene la captura de imagen y actualiza el texto del botón
    def stopCapture(self):
        if self.ui.captureButton.isChecked(): 
            self.changeCaptureButton(False) #Llamamos a la función changeCaptureButton que ya se encarga
            #de la gestión del botón dependiendo de su estado, para que ahora ponga Start Capture (ahora la estamos deteniendo)
            self.ui.captureButton.setChecked(False) #Hacemos que no esté apretado, lo que en el compute hará que
            #se dejen de tomar imágenes de cámara cuando se retome la ejecución del cpmpute

    def loadImage(self): #Acabado
        self.timer.stop() #Mientras dure la ejecución de este método no se está ejecutando el compute

        #en este punto estamos seguros de que la cámara está libre
        file_path, _ = QFileDialog.getOpenFileName(
        self, 
        "Cargar Imagen de Fichero", 
        "", 
        "Imágenes (*.jpg *.png *.bmp *.jpeg)"
        )
        if file_path:
            img = cv2.imread(file_path)
            if img is not None:
                #Como sabemos que la imagen seleccionada es válida, no tiene sentido seguir capturando después cuando volvamos al compute, así que hay que actualizar el botón para que tenga un estado coherente.
                self.stopCapture()
                # Actualizamos nuestras variables de trabajo
                self.updateClassImages(img)
                # Actualizamos la interfaz
                self.update()
        
        self.timer.start() #Reactivamos el timer

    def saveImage(self): #Acabado
        self.timer.stop() #Mientras dure la ejecución de este método no se estará ejecutando el compute (es decir, no se está capturando)

        #Hay que saber qué imagen vamos a guardar en cada momento función de si estamos trabajando en color o en gris
        #IMPORTANTE: Con esta asignación no estamos haciendo una copia de esos atributos sino que es una referencia al mismo objeto
        targetImage = self.destColorImage if self.ui.colorButton.isChecked() else self.destGrayImage

        #comprobación de seguridad: no podemos guardar una imagen nula o que no haya cambiado desde la inicialización
        if targetImage is None or not np.any(targetImage):
            QMessageBox.warning(self, "Aviso", "No hay imagen para guardar.")
            self.timer.start() #si da error, evidentemente reiniciamos el timer antes de retornar porque si no se deja desactivado
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Imagen como...", "captura.png", 
            "PNG (*.png);;JPG (*.jpg);;BMP (*.bmp);;JPEG (*.jpeg);;Todos los archivos (*)"
        )
        if file_path:
            #Es posible que al escoger el nombre para la imagen el usuario borre sin querer la extensión. En tal caso le ponemos
            #png por defecto. Si no lo ponemos nada, fallaría al hacer imwrite().
            if not os.path.splitext(file_path)[1]:
                file_path+=".png"
            
            success = cv2.imwrite(file_path, targetImage)
            self.stopCapture() #al igual que en el loadImage(), hay que actualizar el botón de captura para indicar al usuario que tiene que apretarlo
        
        self.timer.start() #retomamos la ejecución del compute con la captura detenida

    def obtainHistImage(self, img, uiElem):
        #Obtenemos dimensiones del frame
        rect = uiElem.geometry()
        width = (rect.width() // 4) * 4  # Aseguramos múltiplo de 4 para evitar distorsión
        height = rect.height()

        #Lienzo en blanco para el histograma, creado con np.full() que es como np.zeros() pero rellenando con el valor que queramos
        hist_img = np.full((height, width, 3), 255, dtype=np.uint8)
        img_gray = None

        if len(img.shape) == 3 and img.shape[2]==3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = img

        bins = 256 #Numero de niveles de gris
        hist = cv2.calcHist([img_gray], [0], None, [bins], [0, 256]) #Calculamos histograma para imagen en grises
        max_val = np.max(hist) #Obtenemos el máximo del histograma, necesario para la normalización

        if max_val > 0:
            line_heights = (height * hist / max_val).astype(int).flatten() #calculamos las alturas de las lineas con la formula dada

            filas = np.arange(height).reshape(-1, 1) #listamos los indices de filas y lo ponemos en forma de vector columna
            x_indices = np.linspace(0, bins - 1, width).astype(int) #"estiramos" los 256 niveles de gris en los X píxeles de ancho del frame para que no sobre
            line_heights_stretched = line_heights[x_indices] #el estirado será el original pero con los índices estirados
            mask = filas >= (height - line_heights_stretched) #aplicamos la máscara: hay que pintar donde la fila (altura) sea mayor (es decir, más bajo) que el techo del valor, para pintar el histograma de abajo a arriba.
            hist_img[mask] = [0, 0, 255] #aplicamos la máscara, pintando en rojo (BGR, rojo es el tercer canal) allí donde dice la máscara
        
        return hist_img
    
    #Inicia todos los diálogos de la clase (para que el init no sea tan grande)
    def initDialogs(self):
        # Cargar el archivo UI correspondiente a la ventana principal
        ui_path = os.path.join(os.path.dirname(__file__),"mainwindow.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        loader = QUiLoader()
        self.ui = loader.load(ui_file, self)
        ui_file.close()

        # Cargar el archivo UI correspondiente al BGRDialog
        ui_path = os.path.join(os.path.dirname(__file__),"channels.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        self.bgr_dialog = loader.load(ui_file, self)
        ui_file.close()

    #Conecta todos los botones de la interfaz con sus métodos correspondientes (para que el init no sea tan grande)
    def connectButtons(self):
        #Conectamos los botones de la interfaz principal
        self.ui.captureButton.clicked.connect(self.changeCaptureButton)  
        self.ui.colorButton.clicked.connect(self.changeColorButton)
        self.ui.loadButton.clicked.connect(self.loadImage)
        self.ui.saveButton.clicked.connect(self.saveImage)
        self.ui.channelsButton.clicked.connect(self.bgr_dialog.show)

        #Conectamos los cambios de valor de los slider a los métodos que actualizan las variables de clase    
        self.bgr_dialog.blueSlider.valueChanged.connect(self.updateB)
        self.bgr_dialog.greenSlider.valueChanged.connect(self.updateG)
        self.bgr_dialog.redSlider.valueChanged.connect(self.updateR)
        self.bgr_dialog.okButton.clicked.connect(self.hideDialog) #El botón Ok tan solo esconde el diálogo
        self.bgr_dialog.finished.connect(self.hideDialog) #Conecto la terminación de la ventana (cierre con la cruceta)
        #con el método hideDialog para que el channelsButton se desapriete. No pasa nada por llamar a hide() aunque esté oculta ya

    def updateB(self, val): self.levelB = val
    def updateG(self, val): self.levelG = val
    def updateR(self, val): self.levelR = val

    def hideDialog(self):
        #No pasa nada que se ejecute esto tras el evento finisher de cerrar con la cruceta. 
        #No pasa nada por ocultar con el evento finished, no lanza error. Este método se conecta al evento finished para que se desapriete el botón
        #también al cerrar con la cruceta
        self.bgr_dialog.hide()
        self.ui.channelsButton.setChecked(False) #Para que el botón tenga un estado consistente



if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    app = QApplication(sys.argv)

    # Crear y mostrar la ventana principal
    window = MainWindow()
    window.setWindowTitle('Proyecto de Visión Artificial')
    window.show()  

    sys.exit(app.exec())
