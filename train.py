"""Train a small real neural network on synthetic note photos. No personal data."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
P=Path(__file__).resolve().parent / "dist"; (P/"examples").mkdir(parents=True, exist_ok=True)
labels=['Ready','Blurry','Low contrast']
fonts_train=['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf']
fonts_test=['/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf','/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf']
def page(r, label, fonts):
    im=Image.new('L',(240,240),int(r.integers(221,253)))
    d=ImageDraw.Draw(im)
    f=ImageFont.truetype(fonts[r.integers(len(fonts))],int(r.integers(11,18)))
    for y in range(int(r.integers(12,24)),228,int(r.integers(18,31))):
        words=r.choice(['memory','cache','stack','process','graph','bus','cycle','signal','test','notes'],int(r.integers(2,6)))
        d.text((int(r.integers(9,19)),y),' '.join(words),font=f,fill=int(r.integers(14,88)))
    im=im.rotate(float(r.uniform(-9,9)),Image.Resampling.BICUBIC,fillcolor=im.getpixel((0,0)))
    if label==1: im=im.filter(ImageFilter.GaussianBlur(float(r.uniform(2.0,4.4))))
    else: im=im.filter(ImageFilter.GaussianBlur(float(r.uniform(0,0.75))))
    if label==2: im=ImageEnhance.Contrast(im).enhance(float(r.uniform(.09,.28)))
    a=np.asarray(im,dtype=float); xv=np.linspace(-1,1,240)
    a=a+r.uniform(-32,32)*xv[np.newaxis,:]+r.normal(0,r.uniform(1,5),a.shape)+r.uniform(-25,10)
    return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def feat(im):
    x=np.asarray(im.resize((64,64),Image.Resampling.BILINEAR),dtype=float)/255
    f=[]
    for y in range(0,64,8):
        for z in range(0,64,8):
            b=x[y:y+8,z:z+8]; lap=4*b[1:-1,1:-1]-b[:-2,1:-1]-b[2:,1:-1]-b[1:-1,:-2]-b[1:-1,2:]
            f.extend([b.std()*4, np.abs(lap).mean()*5])
    return f
def dataset(seed,n,fonts):
    r=np.random.default_rng(seed)
    pairs=[(page(r,i%3,fonts),i%3) for i in range(n)]
    return np.array([feat(im) for im,_ in pairs]),np.array([y for _,y in pairs]),pairs
x,y,_=dataset(22,1500,fonts_train); v,z,pairs=dataset(91,450,fonts_test)
sc=StandardScaler().fit(x)
net=MLPClassifier(hidden_layer_sizes=(48,24),max_iter=220,random_state=12,early_stopping=True,validation_fraction=.18).fit(sc.transform(x),y)
guess=net.predict(sc.transform(v))
baseline=LogisticRegression().fit(x.reshape(-1,64,2).mean(axis=1),y)
base=baseline.predict(v.reshape(-1,64,2).mean(axis=1))
cm=confusion_matrix(z,guess).tolist()
chosen=[]
for label in range(3):
    for i,(im,actual) in enumerate(pairs):
        if actual==label and guess[i]==actual and i not in chosen:
            chosen.append(i); im.save(P/'examples'/f'{label}.png'); break
model={'labels':labels,'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'weights':[a.tolist() for a in net.coefs_],'bias':[a.tolist() for a in net.intercepts_]}
metrics={'train':len(y),'test':len(z),'cnn':False,'mlp_balanced':float(balanced_accuracy_score(z,guess)),'baseline_balanced':float(balanced_accuracy_score(z,base)),'confusion':cm,'demo':[{'label':labels[k],'probs':net.predict_proba(sc.transform(v[i:i+1]))[0].tolist(),'features':v[i].tolist()} for k,i in enumerate(chosen)]}
(P/'model.js').write_text('const MODEL='+json.dumps(model,separators=(',',':'))+';\nconst METRICS='+json.dumps(metrics,separators=(',',':'))+';')
(P/'metrics.json').write_text(json.dumps(metrics,indent=2))
print({k:v for k,v in metrics.items() if k!='demo'})
