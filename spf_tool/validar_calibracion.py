import csv
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from matplotlib import colormaps
from ruamel.yaml import YAML

root=Path('datos_extraidos')
out=Path('validacion_calibracion')
out.mkdir(exist_ok=True)
with (root/'correspondencias.csv').open(encoding='utf-8',newline='') as f:
    rows=[row for row in csv.DictReader(f) if row['nube']]
with zipfile.ZipFile('calibracion/extrinseca') as archive:
    cfg=YAML(typ='safe').load(archive.read('Rellis_3D/00004/transforms.yaml').decode())['os1_cloud_node-pylon_camera_node']
q=cfg['q']; t=cfg['t']
x,y,z,w=np.array([q['x'],q['y'],q['z'],q['w']])/np.linalg.norm([q['x'],q['y'],q['z'],q['w']])
r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
t=np.array([t['x'],t['y'],t['z']])
for index in np.linspace(0,len(rows)-1,6,dtype=int):
    row=rows[index]
    cloud=np.load(root/row['nube'],allow_pickle=False)
    xyz=np.stack([cloud['x'].ravel(),cloud['y'].ravel(),cloud['z'].ravel()],axis=1)
    xyz=xyz[np.isfinite(xyz).all(axis=1)&(np.linalg.norm(xyz,axis=1)>0)]
    cam=(xyz-t)@r
    cam=cam[cam[:,2]>0]
    x,y=cam[:,0]/cam[:,2],cam[:,1]/cam[:,2]
    valid=(np.abs(x)<.5)&(np.abs(y)<.35)
    cam,x,y=cam[valid],x[valid],y[valid]
    r2=x*x+y*y; radial=1-.134313*r2-.025905*r2*r2
    xd=x*radial+2*.002181*x*y+.00084*(r2+2*x*x)
    yd=y*radial+.002181*(r2+2*y*y)+2*.00084*x*y
    u=2813.643275*xd+969.285772; v=2808.326079*yd+624.049972
    valid=np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<1920)&(v>=0)&(v<1200)
    u,v,cam=u[valid],v[valid],cam[valid]
    # Dibuja de lejos a cerca para que los puntos cercanos queden visibles.
    order=np.argsort(cam[:,2])[::-1]; u,v,cam=u[order],v[order],cam[order]
    image=Image.open(root/row['imagen']).convert('RGB')
    draw=ImageDraw.Draw(image)
    colors=(colormaps['turbo'](np.clip(np.linalg.norm(cam,axis=1)/30,0,1))[:,:3]*255).astype('uint8')
    for px,py,c in zip(u,v,colors):
        px,py=int(round(px)),int(round(py));draw.ellipse((px-2,py-2,px+2,py+2),fill=tuple(map(int,c)))
    target=out/f'fotograma_{index:03d}.jpg'
    image.save(target,quality=92)
    print(f'{target}: diferencia {row["diferencia_ms"]} ms, {len(u)} puntos')
