from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QDialog
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QFile, QTimer
from PySide6.QtGui import QPainter, QImage
from PySide6.QtGui import QIcon # O PyQt5 según uses
from PySide6.QtWidgets import QListWidgetItem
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

        self.connectButtons()

        #Imagenes para procesamiento (cálculo de descriptores, comparaciones, etc)        
        self.srcImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.dstImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        self.backgroundImage = None #La imagen de fondo base cargada por el usuario
        self.combinedImage   = None #La que se calcula a partir de self.backgroundImage en self.combineImages()

        self.imagesToShow = []
        self.newImage     = False
        self.imageLoaded  = False
        self.backgroundLoaded = False

        #Inicialización de variables de clase
        self.showImageMode = "Color"
        self.model = "ENet"
        self.combining = False
        self.colorPercentage = 0

        #Categorias y colores de los distintos modelos:
        self.enetClasses = []
        self.enetColors  = []
        self.fcnClasses  = []
        self.fcnColors   = []

        #Blobs (inputs válidos para los modelos) para cada modelo:
        self.enetBlob = None
        self.fcnBlob  = None

        #Modelos:
        self.fcn  = None
        self.enet = None

        #Máscara y mapa de clases (a qué clase pertenece cada píxel). Ambos se calculan al segmentar.
        self.segmentMask = None
        self.classMap    = None

        #Cargamos los modelos (se hace una sola vez)
        self.loadModels()

        #Actualizamos las categorías de acuerdo al modelo que hay cargado por defecto al empezar (ENet)
        self.updateCategories()

        self.timer = QTimer()
        self.timer.setInterval(33) #periodo de 33
        self.timer.timeout.connect(self.compute)
        self.timer.start()

        self.ui.show()
        self.resize(self.ui.geometry().width(), self.ui.geometry().height())

    def compute(self):
        self.imagesToShow = [] #Limpiamos el contenido de imagesToShow

        rightImageToShow = self.combinedImage if self.showImageMode == "Combined" and self.backgroundLoaded else self.dstImage

        self.imagesToShow.append((self.srcImage, self.ui.leftImageFrame))
        self.imagesToShow.append((rightImageToShow, self.ui.rightImageFrame))
        
        if self.newImage: 
            self.updateBlobs() #Esto se hace siempre que haya una nueva imagen

            #Si antes ya he segmentado con la imagen anterior, ahora vuelvo a segmentar con la nueva imagen con los blobs actualizados
            if self.classMap is not None:
                self.segmentImage()

            self.newImage = False #Ponemos a false, no haremos los cálculos hasta que se añada otra imagen
            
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

    def loadModels(self):
        self.fcn  = cv2.dnn.readNetFromCaffe('./netData/models/fcn.prototxt', './netData/models/fcn.caffemodel')
        self.enet = cv2.dnn.readNetFromTorch('./netData/models/enet-model.net')

        #Cargamos las clases correspondientes de ambos modelos
        with open('./netData/models/enet-classes.txt', 'r') as f:
            self.enetClasses = [line.strip() for line in f.readlines() if line.strip()]

        with open('./netData/models/fcn-classes.txt', 'r') as f:
            self.fcnClasses = [line.strip() for line in f.readlines() if line.strip()]

        #Cargamos los colores correspondientes de ambos modelos
        with open('./netData/models/enet-colors.txt', 'r') as f:
            for line in f:
                if line.strip():
                    # Dividimos por coma, convertimos a entero y creamos una lista/tupla
                    color = [int(c) for c in line.strip().split(',')]
                    self.enetColors.append(color)

        with open('./netData/models/enet-colors.txt', 'r') as f:
            for line in f:
                if line.strip():
                    # Dividimos por coma, convertimos a entero y creamos una lista/tupla
                    color = [int(c) for c in line.strip().split(',')]
                    self.enetColors.append(color)

        with open('./netData/models/fcn-colors.txt', 'r') as f:
            for line in f:
                if line.strip():
                    # Dividimos por coma, convertimos a entero y creamos una lista/tupla
                    color = [int(c) for c in line.strip().split(',')]
                    self.fcnColors.append(color)

        #Convertimos a arrays de Numpy para poder procesarlos más fácilmente
        self.enetColors = np.array(self.enetColors, dtype='uint8')
        self.fcnColors  = np.array(self.fcnColors, dtype='uint8')

    def updateBlobs(self):
        # Parámetros ENet
        size_enet = (1024, 512)
        scalefactor_enet = 1.0 / 255.0

        # Generar el blob para ENet
        # swapRB=True convierte BGR (OpenCV) a RGB
        self.enetBlob = cv2.dnn.blobFromImage(self.srcImage, 
                                  scalefactor=scalefactor_enet, 
                                  size=size_enet, 
                                  mean=(0, 0, 0), 
                                  swapRB=True, 
                                  crop=False)

        fcnAuxImage = cv2.resize(self.srcImage, (500, 330))
        self.fcnBlob = cv2.dnn.blobFromImage(fcnAuxImage, size=(500,330), swapRB=False, scalefactor=1.0)

        # Parámetros FCN
        size_fcn = (500, 330)
        scalefactor_fcn = 1.0
        # Media típica (B, G, R) para modelos Caffe
        mean_fcn = cv2.mean(self.srcImage) 

        # Generar el blob para FCN
        # swapRB=False mantiene el formato BGR original de OpenCV
        self.fcnBlob = cv2.dnn.blobFromImage(self.srcImage, 
                                        scalefactor=scalefactor_fcn, 
                                        size=size_fcn, 
                                        mean=mean_fcn[:3],  #sacamos solo los 3 primeros valores (B, G, R)
                                        swapRB=False, 
                                        crop=False)
       
    def segmentImage(self):

        if not self.imageLoaded: #Si no hay una imagen cargada abandono el metodo
            return
        
        model  = self.enet if self.model == "ENet" else self.fcn
        blob   = self.enetBlob if self.model == "ENet" else self.fcnBlob

        model.setInput(blob)
        output = model.forward()

        output = output[0] #Nos quedamos con lo importante quitando el batch
        self.classMap = np.argmax(output, axis=0) #Nos quedamos con el índice de a qué clase pertenece cada píxel

        self.applyMask()

    #Inicia todos los diálogos de la clase (para que el init no sea tan grande) <- así esta completo ya
    def initDialogs(self):
        # Cargar el archivo UI correspondiente a la ventana principal
        ui_path = os.path.join(os.path.dirname(__file__),"mainwindow.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)
        loader = QUiLoader()
        self.ui = loader.load(ui_file, self)
        ui_file.close()

        dialog_ui_path = os.path.join(os.path.dirname(__file__), "categoriesDialog.ui")
        dialog_ui_file = QFile(dialog_ui_path)
        dialog_ui_file.open(QFile.ReadOnly)
        self.dialog_ui = loader.load(dialog_ui_file, self)
        dialog_ui_file.close

    #Conecta todos los botones de la interfaz con sus métodos correspondientes (para que el init no sea tan grande)
    def connectButtons(self):
        self.ui.colorPercentageScroll.valueChanged.connect(self.updateColorPercentage)
        self.ui.showImageComboBox.currentTextChanged.connect(self.updateShowImageMode)
        self.ui.modelComboBox.currentTextChanged.connect(self.updateModel)
        self.ui.segmentImageButton.clicked.connect(self.segmentImage)
        self.ui.selectCategoriesButton.clicked.connect(self.dialog_ui.show)
        self.ui.loadImageButton.clicked.connect(self.loadImage)
        self.ui.loadBackgroundButton.clicked.connect(self.loadBackground)
        self.ui.combineImagesButton.clicked.connect(self.combineImages)

        self.dialog_ui.okButton.clicked.connect(lambda: self.hideDialog(self.dialog_ui, self.ui.selectCategoriesButton))
        self.dialog_ui.finished.connect(lambda: self.hideDialog(self.dialog_ui, self.ui.selectCategoriesButton))

        #Cuando el usuario cambia una categoria llamo a applyMask(), el cual se ejecutara solo si hay un classMap cargado 
        self.dialog_ui.listWidget.itemChanged.connect(self.applyMask)
        self.dialog_ui.checkAllButton.stateChanged.connect(self.checkCategories)

    def hideDialog(self, dialog, button):
        #No pasa nada que se ejecute esto tras el evento finisher de cerrar con la cruceta. 
        #No pasa nada por ocultar con el evento finished, no lanza error. Este método se conecta al evento finished para que se desapriete el botón
        #también al cerrar con la cruceta
        dialog.hide()
        button.setChecked(False) #Para que el botón tenga un estado consistente 

    def loadImage(self): #Acabado
        self.timer.stop() #Mientras dure la ejecución de este método no se está ejecutando el compute

        file_path, _ = QFileDialog.getOpenFileName(
        self, 
        "Cargar Imagen de Fichero", 
        "", 
        "Imágenes (*.jpg *.png *.bmp *.jpeg)"
        )
        if file_path:
            img = cv2.imread(file_path)
            if img is not None:
                # Actualizamos nuestras variables de trabajo
                self.updateClassImages(img)
            
                #Establecemos que hay una nueva imagen cargada
                self.newImage    = True
                self.imageLoaded = True            

                # Actualizamos la interfaz
                self.update()
        
        self.timer.start() #Reactivamos el timer
    
    def loadBackground(self):
        self.timer.stop() #Mientras dure la ejecución de este método no se está ejecutando el compute

        file_path, _ = QFileDialog.getOpenFileName(
        self, 
        "Cargar Imagen de Fichero", 
        "", 
        "Imágenes (*.jpg *.png *.bmp *.jpeg)"
        )
        if file_path:
            img = cv2.imread(file_path)
            if img is not None:
                # Actualizamos nuestras variables de trabajo
                aux_img = cv2.resize(img, (WIDTH, HEIGHT))
                self.backgroundImage = copy.deepcopy(aux_img)
                self.combinedImage   = copy.deepcopy(aux_img) #Provisionalmente hago que la combinada sea una copia del fondo para poder mostrarlo tal cual
                self.backgroundLoaded = True
                self.update()
        
        self.timer.start() #Reactivamos el timer

    def updateClassImages(self, image):
        self.srcImage = cv2.resize(image, (WIDTH, HEIGHT))
        self.dstImage = copy.deepcopy(self.srcImage)

    def updateShowImageMode(self, val): self.showImageMode = val

    def updateColorPercentage(self, val): 
        self.colorPercentage = val
        self.applyMask() #No es lo que hay que hacer
        
    def updateModel(self, val): 
        self.model = val
        self.updateCategories() #Actualizamos las categorias que enseñamos en el diálogo ya que se ha seleccionado otro modelo

        #Si hay un classMap ya establecido, es decir, ya hemos segmentado de antes, entonces vuelvo a segmentar al cambiar de modelo, aunque esté
        #todavía la imagen del otro modelo
        if self.classMap is not None:
            self.segmentImage()

    def applyMask(self):

        colors = self.enetColors if self.model == "ENet" else self.fcnColors

        if self.classMap is not None and self.showImageMode != "Combined":

            selected = self.getSelectedCategories()
            
            temp_class_map = self.classMap.copy()
            not_selected = ~np.isin(temp_class_map, selected)
            temp_class_map[not_selected] = 0
            self.segmentMask = colors[temp_class_map].astype("uint8")

            #Ahora, añadimos la máscara de colores a aplicar a la imagen
            self.segmentMask = cv2.resize(self.segmentMask, (self.srcImage.shape[1], self.srcImage.shape[0]), interpolation=cv2.INTER_NEAREST) #Ajustamos la máscara al tamaño de la imagen                

            beta  = self.colorPercentage / 100
            alpha = 1.0 - beta
            self.dstImage = cv2.addWeighted(self.srcImage, alpha, self.segmentMask, beta, 0)

    def updateCategories(self):

        list_widget = self.dialog_ui.listWidget
        classes = self.enetClasses if self.model == "ENet" else self.fcnClasses #Tomamos la lista de clases correspondiente

        #Como actualizamos las categorias, hay que actualizar tambien el texto del boton del diálogo
        new_text = "Check all"
        self.dialog_ui.checkAllButton.setText(new_text)
        
        self.dialog_ui.checkAllButton.blockSignals(True)
        self.dialog_ui.checkAllButton.setCheckState(Qt.Unchecked)
        self.dialog_ui.checkAllButton.blockSignals(False)

        #Bloqueo que la actualización de categorías emita ninguna señal para no estar llamando a applyMask()
        list_widget.blockSignals(True)

        list_widget.clear()
        for c in classes:
            # 1. Crear el ítem con el texto de la categoría
            item = QListWidgetItem(c)
        
            # 2. Hacerlo "Checkable" (que tenga la casilla)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        
            # 3. Establecer estado inicial (desmarcado por defecto)
            item.setCheckState(Qt.Unchecked)
        
            # 4. Añadirlo al widget
            list_widget.addItem(item)
    
        list_widget.blockSignals(False)

    def getSelectedCategories(self):
        list_widget = self.dialog_ui.listWidget
        selected = []
    
        for i in range(list_widget.count()):
            item = list_widget.item(i)
            # Comprobamos si está marcado
            if item.checkState() == Qt.Checked:
                selected.append(i)
            
        return selected #Devuelve las categorías que estén seleccionadas en el momento de segmentar

    def checkCategories(self, state):
        new_text = "Uncheck all" if state == 2 else "Check all"
        self.dialog_ui.checkAllButton.setText(new_text)
        list_widget = self.dialog_ui.listWidget
        
        check_state = Qt.Checked if state == 2 else Qt.Unchecked
        for i in range(list_widget.count()):
            item = list_widget.item(i)
            item.setCheckState(check_state)

        self.applyMask()

    def combineImages(self):

        #Si no estoy combinando, retorno, o srcImage no ha sido cargada aún, o el usuario aún no ha segmentado, se retorna.
        if self.showImageMode == "Color" or not self.imageLoaded or not self.backgroundLoaded or self.classMap is None:
            return

        h, w = self.srcImage.shape[:2]
        full_class_map = cv2.resize(self.classMap, (w, h), interpolation=cv2.INTER_NEAREST)

        #Si estoy combinando las imágenes, puedo continuar
        selected = self.getSelectedCategories()

        #Creamos la máscara. Básicamente, será True para aquellos pixeles que están seleccionados y cuya clase es distinta de 0 (es decir, no son fondo)
        valid_mask = np.isin(full_class_map, selected) & (full_class_map != 0)
        
        combined   = copy.deepcopy(self.backgroundImage)
        combined[valid_mask] = self.srcImage[valid_mask]
    
        self.combinedImage = combined

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    app = QApplication(sys.argv)

    # Crear y mostrar la ventana principal
    window = MainWindow()
    window.setWindowTitle('Proyecto de Visión Artificial')
    window.show()  

    sys.exit(app.exec())
