import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from tensorflow.keras import layers as L
from docx import Document
from docx.shared import Inches
import time

# Execute no Google Colab com GPU. Instale python-docx se necessário.
tf.keras.utils.set_random_seed(42)
(x,y),(xt,yt)=tf.keras.datasets.mnist.load_data()
x=x[...,None].astype('float32')/255
xt=xt[...,None].astype('float32')/255

def conv(n,k=3): return L.Conv2D(n,k,padding='same',activation='relu')
def pool(): return L.MaxPooling2D(2)
def dense(n): return L.Dense(n,activation='relu')
def out(): return L.Dense(10,activation='softmax')
models={
'MLP': tf.keras.Sequential([L.Input((28,28,1)),L.Flatten(),dense(256),dense(128),L.Dropout(.25),out()]),
'LeNet-5': tf.keras.Sequential([L.Input((28,28,1)),L.Conv2D(6,5,activation='tanh',padding='same'),L.AveragePooling2D(2),L.Conv2D(16,5,activation='tanh'),L.AveragePooling2D(2),L.Flatten(),L.Dense(120,activation='tanh'),L.Dense(84,activation='tanh'),out()]),
'MiniVGGNet': tf.keras.Sequential([L.Input((28,28,3)),conv(32),conv(32),pool(),L.Dropout(.25),conv(64),conv(64),pool(),L.Dropout(.25),L.Flatten(),dense(512),L.Dropout(.5),out()]),
'AlexNet adaptada': tf.keras.Sequential([L.Input((28,28,1)),conv(64,5),pool(),conv(192),pool(),conv(384),conv(256),conv(256),pool(),L.Flatten(),dense(512),L.Dropout(.5),dense(256),L.Dropout(.5),out()])}
rows=[]
doc=Document()
doc.add_heading('Classificação e verificação de desempenho em MLP e Deep Learning',0)
doc.add_paragraph('Vladimir Gonçalves Veiga | Sistemas de Informação')
doc.add_paragraph('GitHub: [inserir link do repositório publicado]')
doc.add_heading('Metodologia',1)
doc.add_paragraph('MNIST: 60.000 imagens de treinamento (10% para validação) e 10.000 de teste. Pixels normalizados entre 0 e 1. Adam, entropia cruzada categórica esparsa, 10 épocas, lotes de 128. Precision, recall e F1 calculados pela média macro das dez classes. A MiniVGG recebe três canais idênticos, sem adicionar informação de cor.')
for name,m in models.items():
    a,b=(np.repeat(x,3,axis=-1),np.repeat(xt,3,axis=-1)) if name=='MiniVGGNet' else (x,xt)
    m.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    m.summary()
    start=time.perf_counter()
    m.fit(a,y,epochs=10,batch_size=128,validation_split=.1,verbose=2)
    elapsed=time.perf_counter()-start
    p=m.predict(b,batch_size=128).argmax(axis=1)
    rows.append([name,accuracy_score(yt,p),precision_score(yt,p,average='macro',zero_division=0),recall_score(yt,p,average='macro',zero_division=0),f1_score(yt,p,average='macro',zero_division=0),m.count_params(),elapsed])
    fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay.from_predictions(yt,p,labels=list(range(10)),ax=ax,cmap='Blues',colorbar=False); ax.set_title(name); ax.set_xlabel('Classe prevista'); ax.set_ylabel('Classe real'); fig.tight_layout(); fig.savefig(name+'.png',dpi=160); plt.close(fig)
    doc.add_page_break(); doc.add_heading(name,1)
    doc.add_picture(name+'.png',width=Inches(5.7))
    lines=[]; m.summary(print_fn=lines.append)
    if name=='AlexNet adaptada':
        doc.add_paragraph('Cinco convoluções (64, 192, 384, 256, 256 filtros), ReLU, três max pooling 2×2, Flatten, densas 512 e 256 com dropout 0,5 e saída Softmax de 10 classes. Adaptada às imagens 28×28; não é a AlexNet original.')
        t=doc.add_table(rows=1,cols=3); t.style='Table Grid'
        for c,v in zip(t.rows[0].cells,['Camada','Saída','Parâmetros']): c.text=v
        for layer in m.layers:
            for c,v in zip(t.add_row().cells,[layer.name,str(layer.output.shape),str(layer.count_params())]): c.text=v
cols=['Modelo','Accuracy','Precision','Recall','F1','Parâmetros','Tempo (s)']
df=pd.DataFrame(rows,columns=cols); df.to_csv('metricas.csv',index=False); print(df)
doc.add_page_break(); doc.add_heading('Comparação dos resultados',1)
t=doc.add_table(rows=1,cols=5); t.style='Table Grid'
for c,v in zip(t.rows[0].cells,cols[:5]): c.text=v
for r in rows:
    for c,v in zip(t.add_row().cells,[r[0]]+[f'{v:.4f}' for v in r[1:5]]): c.text=v
best=df.loc[df.F1.idxmax()]; doc.add_heading('Conclusão',1)
doc.add_paragraph(f'O maior F1 macro foi obtido por {best.Modelo} ({best.F1:.4f}). A comparação abaixo considera diferenças observadas neste experimento, sem generalizar para outras bases.')
for r in rows:
    others=[s for s in rows if s[0]!=r[0]]
    doc.add_paragraph(f'{r[0]}: accuracy {r[1]:.4f}, precision {r[2]:.4f}, recall {r[3]:.4f}, F1 {r[4]:.4f}; {r[5]:,} parâmetros; treinamento {r[6]:.1f} s. F1 em relação aos demais: '+ '; '.join(f'{s[0]}: {r[4]-s[4]:+.4f}' for s in others)+'.')
doc.add_paragraph('A MLP não explora explicitamente a estrutura espacial. LeNet usa convoluções com menor profundidade. MiniVGG utiliza blocos convolucionais e dropout. AlexNet adaptada possui cinco convoluções e maior profundidade; a vantagem prática depende das métricas e do custo medido. Os tempos dependem do hardware.')
doc.add_heading('Referências',1)
doc.add_paragraph('LeCun et al. Gradient-Based Learning Applied to Document Recognition. 1998. DOI: 10.1109/5.726791.\nKrizhevsky, Sutskever e Hinton. ImageNet Classification with Deep Convolutional Neural Networks. NeurIPS, 2012.\nSimonyan e Zisserman. Very Deep Convolutional Networks for Large-Scale Image Recognition. arXiv:1409.1556.\nTensorFlow: https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data')
doc.save('Trabalho_IA_resultados.docx')
