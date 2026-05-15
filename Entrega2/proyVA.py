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

        #Inicialización de la lista de operaciones a aplicar, cada una va con un booleano que indica si esa operacion se aplica o no en ese momento
        self.operationsToApply = [(0, True) , (0,False) , (0,False) , (0,False)]

        #Inicialización de las variables relativas a las operaciones a aplicar
        self.opIndex = 0
        self.kernelWidth = 3 #Importante: este kernelWidth es del kernel usado para transformaciones morfológicas (dilate y erode) y los blur,
        #el kernel del filtro lineal es de 3x3 de forma fija (son sus valores, no sus dimensiones, los que son dados por el usuario), mientras
        #que en este la dimensión es variable pero está siempre lleno de 1.
        self.threshold = 120

        #Inicialización del kernel como una matriz de 0 con un 1 en el centro, tal y como viene por defecto
        self.kernel = np.zeros((3,3), np.int8) #El tamaño de este es 3x3 de forma fija
        self.kernel[1, 1] = 1 #En el centro del kernel 
        self.addedValue = 0

        #Ampliacion:
        self.SHAPES = [
            cv2.MORPH_RECT,     # Índice 0
            cv2.MORPH_CROSS,    # Índice 1
            cv2.MORPH_ELLIPSE,  # Índice 2
            cv2.MORPH_DIAMOND   # Índice 3
        ]
        self.currentShape = cv2.MORPH_RECT #Inicialmente por defecto es un rectángulo (todo a 1)
        self.morph_kernel = cv2.getStructuringElement(self.currentShape, (self.kernelWidth, self.kernelWidth)) #Por defecto es MORPH_RECT

        #Inicialización de la tabla como un array de 4 filas y 2 columnas con los valores por defecto de la interfaz
        self.grayLevelsTable = np.array([
            [0, 0],
            [85, 85],
            [170, 170],
            [255, 255]
        ], dtype=np.uint8)

        self.operations = {
            0: self.transformPixel,
            1: self.applyThreshold,
            2: self.equalize,
            3: self.applyGaussianBlur,
            4: self.applyMedianBlur,
            5: self.applyLinearFilter,
            6: self.dilate,
            7: self.erode,
            8: self.applySeveral
        }
 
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

        if self.opIndex >= 0 and self.opIndex <=8: #Comprobación de seguridad del índice
            self.destGrayImage = self.operations[self.opIndex](self.grayImage) #Hacemos la llamada al método indicado por self.opIndex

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
        self.colorImage = cv2.resize(image, (WIDTH, HEIGHT))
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

        # Cargar el archivo UI correspondiente al TransformationDialog
        ui_path = os.path.join(os.path.dirname(__file__),"pixelTForm.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        self.transformation_dialog = loader.load(ui_file, self)
        ui_file.close()

        # Cargar el archivo UI correspondiente al KernelDialog
        ui_path = os.path.join(os.path.dirname(__file__),"lFilterForm.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        self.kernel_dialog = loader.load(ui_file, self)
        ui_file.close()

        # Cargar el archivo UI correspondiente al OperationDialog
        ui_path = os.path.join(os.path.dirname(__file__),"operOrderForm.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        self.operation_dialog = loader.load(ui_file, self)
        ui_file.close()

    #Conecta todos los botones de la interfaz con sus métodos correspondientes (para que el init no sea tan grande)
    def connectButtons(self):
        #Conectamos los botones de la interfaz principal (parte derecha)
        self.ui.captureButton.clicked.connect(self.changeCaptureButton)  
        self.ui.colorButton.clicked.connect(self.changeColorButton)
        self.ui.loadButton.clicked.connect(self.loadImage)
        self.ui.saveButton.clicked.connect(self.saveImage)
        self.ui.channelsButton.clicked.connect(self.bgr_dialog.show)

        #Conectamos los botones ed la interfaz principal (parte de abajo)
        #self.ui.setTransformationButton.clicked.connect()

        #Conectamos los cambios de valor de los slider a los métodos que actualizan las variables de clase    
        self.bgr_dialog.blueSlider.valueChanged.connect(self.updateB)
        self.bgr_dialog.greenSlider.valueChanged.connect(self.updateG)
        self.bgr_dialog.redSlider.valueChanged.connect(self.updateR)
        self.bgr_dialog.okButton.clicked.connect(lambda: self.hideDialog(self.bgr_dialog, self.ui.channelsButton)) #El botón Ok tan solo esconde el diálogo
        self.bgr_dialog.finished.connect(lambda: self.hideDialog(self.bgr_dialog, self.ui.channelsButton)) #Conecto la terminación de la ventana (cierre con la cruceta)
        #con el método hideDialog para que el channelsButton se desapriete. No pasa nada por llamar a hide() aunque esté oculta ya

        #BOTONES DE LA PRÁCTICA 2:
        self.ui.transformationButton.clicked.connect(self.transformation_dialog.show)
        self.ui.kernelButton.clicked.connect(self.kernel_dialog.show)
        self.ui.operationButton.clicked.connect(self.operation_dialog.show)

        #Ampliación de elementos estructurales:
        self.ui.shapeComboBox.currentIndexChanged.connect(self.updateMorphKernel)

        self.transformation_dialog.okButton.clicked.connect(lambda: self.hideDialog(self.transformation_dialog, self.ui.transformationButton))
        self.transformation_dialog.finished.connect(lambda: self.hideDialog(self.transformation_dialog, self.ui.transformationButton))
        self.transformation_dialog.grayTransform.itemChanged.connect(lambda val: self.updatedCell(val, self.grayLevelsTable))

        self.kernel_dialog.okButton.clicked.connect(lambda: self.hideDialog(self.kernel_dialog, self.ui.kernelButton))
        self.kernel_dialog.finished.connect(lambda: self.hideDialog(self.kernel_dialog, self.ui.kernelButton))
        self.kernel_dialog.kernelTable.itemChanged.connect(lambda val: self.updatedCell(val, self.kernel))
        self.kernel_dialog.addedVBox.valueChanged.connect(self.updateAddedValue)

        self.operation_dialog.okButton.clicked.connect(lambda: self.hideDialog(self.operation_dialog, self.ui.operationButton))
        self.operation_dialog.finished.connect(lambda: self.hideDialog(self.operation_dialog, self.ui.operationButton))

        self.operation_dialog.operationComboBox1.currentIndexChanged.connect(lambda val: self.changeOperationToApply(val, 0))
        self.operation_dialog.operationComboBox2.currentIndexChanged.connect(lambda val: self.changeOperationToApply(val, 1))
        self.operation_dialog.operationComboBox3.currentIndexChanged.connect(lambda val: self.changeOperationToApply(val, 2))
        self.operation_dialog.operationComboBox4.currentIndexChanged.connect(lambda val: self.changeOperationToApply(val, 3))

        self.operation_dialog.firstOperCheckBox.toggled.connect(lambda val: self.changeOnOperationMark(val, 0))
        self.operation_dialog.secondOperCheckBox.toggled.connect(lambda val: self.changeOnOperationMark(val, 1))
        self.operation_dialog.thirdOperCheckBox.toggled.connect(lambda val: self.changeOnOperationMark(val, 2))
        self.operation_dialog.fourthOperCheckBox.toggled.connect(lambda val: self.changeOnOperationMark(val, 3))

        self.ui.operationBox.currentIndexChanged.connect(self.updateOperationIndex)
        self.ui.thresholdValueBox.valueChanged.connect(self.updateThreshold) #es llamada por cada cambio de valor aunque sea escrito a mano
        self.ui.kernelValueBox.editingFinished.connect(self.updateKernelWidth) #es llamada por cada cambio de valor aunque sea escrito a mano

    def updateB(self, val): self.levelB = val
    def updateG(self, val): self.levelG = val
    def updateR(self, val): self.levelR = val

    def updateOperationIndex(self, val): self.opIndex = val
    def updateThreshold(self, val): self.threshold = val
    def updateAddedValue(self, val): self.addedValue = val

    def updateKernelWidth(self):
        val = self.ui.kernelValueBox.value()
        if val % 2 != 0:    
            self.kernelWidth = val
        else:
            self.ui.kernelValueBox.blockSignals(True)
            self.ui.kernelValueBox.setValue(val+1)
            self.ui.kernelValueBox.blockSignals(False)

    #Actualizamos la forma actual y, en consecuencia, también el kernel que se usa para las transformaciones morfológicas
    def updateMorphKernel(self, val):
        self.currentShape = self.SHAPES[val] #Indexamos por el valor correspondiente para actualizar la forma actual
        self.morph_kernel = cv2.getStructuringElement(self.currentShape, (self.kernelWidth, self.kernelWidth)) #Actualizamos el kernel

    #Por defecto consideramos que, si se llama a este método, es porque esa operación se puede aplicar (True)
    #Lo que hace es actualizar la operación i-ésima (Se llama tras el evento currentIndexChanged del QComboBox correspondiente)
    def changeOperationToApply(self, val, index): self.operationsToApply[index] = (val, True)
    
    #Al marcar o desmarcar una de las operaciones en operation_dialog, se guarda True o False (dependiendo de si hemos marcado o desmarcado respectivamente)
    #en la posición correspondiente de la lista self.operationsToApply
    def changeOnOperationMark(self, val, index):
        (op, boolean) = self.operationsToApply[index]
        self.operationsToApply[index] = (op, val) #Almacenamos el nuevo booleano que viene por parámetro pero conservando la operación que había.

    #Uso este mismo método para actualizar el Kernel y para actualizar la LUT porque la mayoría del código es idéntico
    def updatedCell(self, item, varToUpdate):
        fila = item.row()
        columna = item.column()
        try:
            val = float(item.text())
            varToUpdate[fila, columna] = val
            print(varToUpdate)
        except ValueError:
            # Si el usuario escribe algo que no es un número (ej. letras)
            # Volvemos a poner el valor que tenía el kernel para evitar errores
            print("Error: El valor introducido no es numérico.")
            item.setText(str(varToUpdate[fila, columna]))

    def hideDialog(self, dialog, button):
        #No pasa nada que se ejecute esto tras el evento finisher de cerrar con la cruceta. 
        #No pasa nada por ocultar con el evento finished, no lanza error. Este método se conecta al evento finished para que se desapriete el botón
        #también al cerrar con la cruceta
        dialog.hide()
        button.setChecked(False) #Para que el botón tenga un estado consistente 

    #Primero construye la tabla LUT real (variable de método, no de clase) a partir de self.grayLevelsTable y la pasa a cv2.lut
    def transformPixel(self, srcImage): 
        x = self.grayLevelsTable[:, 0]
        y = self.grayLevelsTable[:, 1]
        
        x_lineal = np.arange(256)
        lut = np.interp(x_lineal, x, y).astype(np.uint8)
        return cv2.LUT(srcImage, lut)

    def applyThreshold(self, srcImage): 
        _,auxImage = cv2.threshold(srcImage, thresh=self.threshold, maxval=255, type=cv2.THRESH_BINARY)
        return auxImage

    def equalize(self, srcImage): return cv2.equalizeHist(srcImage)
    def applyGaussianBlur(self, srcImage): return cv2.GaussianBlur(srcImage, ksize=(self.kernelWidth, self.kernelWidth), sigmaX= self.kernelWidth/5)
    def applyMedianBlur(self, srcImage): return cv2.medianBlur(srcImage, ksize=self.kernelWidth)

    def applyLinearFilter(self, srcImage): 
        auxImage = cv2.filter2D(srcImage, ddepth=-1, kernel=self.kernel)
        return cv2.add(auxImage, self.addedValue)

    def dilate(self, srcImage):
        _, auxImage =  cv2.threshold(srcImage, thresh=self.threshold, maxval=255, type=cv2.THRESH_BINARY)
        return cv2.dilate(auxImage, kernel=self.morph_kernel, iterations=1)

    def erode(self, srcImage):
        _, auxImage =  cv2.threshold(srcImage, thresh=self.threshold, maxval=255, type=cv2.THRESH_BINARY)  
        return cv2.erode(auxImage, kernel=self.morph_kernel, iterations=1)
        
    def applySeveral(self, srcImage):

        auxImage = srcImage
        for (op, boolean) in self.operationsToApply:
            if boolean:
                auxImage = self.operations[op](auxImage)

        return auxImage
        



if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    app = QApplication(sys.argv)

    # Crear y mostrar la ventana principal
    window = MainWindow()
    window.setWindowTitle('Proyecto de Visión Artificial')
    window.show()  

    sys.exit(app.exec())
