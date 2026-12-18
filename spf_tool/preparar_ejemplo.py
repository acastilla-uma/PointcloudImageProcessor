import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from ruamel.yaml import YAML

root = Path('datos_extraidos')
out = Path('datos_preparados/ejemplo')
out.mkdir(parents=True, exist_ok=True)
# La primera imagen coincide con la secuencia 00004 en el índice oficial de RELLIS-3D.
with zipfile.ZipFile('calibracion/extrinseca') as z:
    cfg = YAML(typ='safe').load(z.read('Rellis_3D/00004/transforms.yaml').decode())['os1_cloud_node-pylon_camera_node']
q, t = cfg['q'], cfg['t']
x, y, z, w = np.array([q['x'], q['y'], q['z'], q['w']]) / np.linalg.norm([q['x'], q['y'], q['z'], q['w']])
r = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
t = np.array([t['x'], t['y'], t['z']])
cloud = np.load(root/'nubes/1581791701333329920.npy', allow_pickle=False)
xyz = np.stack([cloud['x'].ravel(), cloud['y'].ravel(), cloud['z'].ravel()], axis=1)
xyz = xyz[np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1)>0)]
# El ejemplo oficial invierte la transformación almacenada en YAML.
cam = (xyz - t) @ r
cam = cam[cam[:,2] > 0]
x, y = cam[:,0]/cam[:,2], cam[:,1]/cam[:,2]
# Limitar a un cono mayor que el campo de visión impide que el polinomio
# de distorsión pliegue puntos muy alejados dentro de la imagen.
cone = (np.abs(x) < 0.5) & (np.abs(y) < 0.35)
cam, x, y = cam[cone], x[cone], y[cone]
r2 = x*x+y*y
k1,k2,p1,p2,k3 = -0.134313,-0.025905,0.002181,0.00084,0.0
radial = 1+k1*r2+k2*r2**2+k3*r2**3
xd = x*radial+2*p1*x*y+p2*(r2+2*x*x)
yd = y*radial+p1*(r2+2*y*y)+2*p2*x*y
uf = (2813.643275*xd+969.285772)*720/1920
vf = (2808.326079*yd+624.049972)*500/1200
valid = np.isfinite(uf)&np.isfinite(vf)&(uf>=0)&(uf<719.5)&(vf>=0)&(vf<499.5)
u, v, cam = np.rint(uf[valid]).astype(int), np.rint(vf[valid]).astype(int), cam[valid]
# En cada píxel se conserva el punto más próximo en profundidad de cámara.
order = np.argsort(cam[:,2])[::-1]
depth = np.zeros((500,720),dtype=np.float32)
depth[v[order],u[order]] = np.linalg.norm(cam[order],axis=1)
img=Image.open(root/'imagenes/1581791701308598686.png').convert('RGB').resize((720,500),Image.Resampling.LANCZOS)
img.save(out/'imagen.png')
np.save(out/'distancia.npy',depth,allow_pickle=False)
from matplotlib import colormaps
vis=np.asarray(img).copy()
mask=depth>0
colors=(colormaps['turbo'](np.clip(depth[mask]/30,0,1))[:,:3]*255).astype('uint8')
vis[mask]=colors
Image.fromarray(vis).save(out/'proyeccion.png')
info={'secuencia_calibracion':'00004: identificada mediante el índice oficial de imágenes; proyección pendiente de validación métrica','camara_info':'intrínsecos y distorsión del bag','imagen_fuente':'1581791701308598686.png','nube_fuente':'1581791701333329920.npy','diferencia_ms':24.731234,'pixeles_con_puntos':int(mask.sum()),'distancia':'euclídea desde centro de cámara, metros','tamano':[720,500]}
(out/'preparacion.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(info,indent=2,ensure_ascii=False))
