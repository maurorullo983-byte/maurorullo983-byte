# Come mi immagino: tanti fili di luce che arrivano da fuori, passano tutti
# per lo stesso centro e tornano fuori. Sotto, piccola, una casa sul mare.
# blender -b --python ritratto.py -- <cartella> [--test | --anima] [--modelli]
import bpy, sys, os, math
import numpy as np
A=sys.argv[sys.argv.index('--')+1:]; OUT=os.path.abspath(A[0]); os.makedirs(OUT,exist_ok=True)
TEST='--test' in A; ANIMA='--anima' in A; MODELLI='--modelli' in A
rng=np.random.default_rng(14); SIM=6
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; col=sc.collection

def filo(a,phi0,tau,alt,n=120):
    t=np.linspace(0,2*np.pi,n,endpoint=False)
    rho=.10+.035*a+a*(1-np.cos(t))*.5*1.15
    z=alt*a*np.sin(t)*(1+.18*np.cos(t))
    phi=phi0+tau*np.sin(t)+.35*(1-np.cos(t))
    return np.stack([rho*np.cos(phi),rho*np.sin(phi),z],1), rho

STOPS=np.array([[1.0,.86,.62],[1.0,.60,.24],[.98,.30,.20],[.62,.22,.55],[.16,.32,.85],[.08,.55,.75]])
def colore(u):
    u=np.clip(u,0,1)*(len(STOPS)-1); i=np.minimum(u.astype(int),len(STOPS)-2); f=(u-i)[...,None]
    return STOPS[i]*(1-f)+STOPS[i+1]*f

def tubi(fili,raggi,lati,forza=1.0):
    V=[];F=[];C=[];b=0
    for (P,rho),r in zip(fili,raggi):
        n=len(P); T=np.roll(P,-1,0)-np.roll(P,1,0); T/=np.linalg.norm(T,axis=1)[:,None]
        up=np.array([0,0,1.])+1e-3; N=np.cross(T,np.cross(P*[1,1,0]+1e-6,up)); N/=np.linalg.norm(N,axis=1)[:,None]+1e-9
        B=np.cross(T,N); ang=np.arange(lati)*2*np.pi/lati
        rr=(r*(.55+.45*np.clip(rho/2.2,0,1)))[:,None,None]
        ring=P[:,None]+rr*(np.cos(ang)[None,:,None]*N[:,None]+np.sin(ang)[None,:,None]*B[:,None])
        V.append(ring.reshape(-1,3))
        i=np.arange(n)[:,None]; j=np.arange(lati)[None]; i2=(i+1)%n; j2=(j+1)%lati
        F.append(np.stack([b+i*lati+j,b+i2*lati+j,b+i2*lati+j2,b+i*lati+j2],-1).reshape(-1,4)); b+=n*lati
        u=rho/3.5; c=colore(u)*(forza*(.62+.35*np.exp(-rho*1.1)))[:,None]; C.append(np.repeat(c,lati,0))
    return np.concatenate(V),np.concatenate(F),np.concatenate(C)

def oggetto(nome,V,F,C=None):
    me=bpy.data.meshes.new(nome); me.from_pydata(V.tolist(),[],F.tolist())
    if C is not None:
        at=me.color_attributes.new('Col','FLOAT_COLOR','POINT'); at.data.foreach_set('color',np.c_[C,np.ones(len(C))].astype('f').ravel())
    me.update(); o=bpy.data.objects.new(nome,me); col.objects.link(o); return o

def luce(nome,forza,c=None):
    m=bpy.data.materials.new(nome); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear()
    o=nt.nodes.new('ShaderNodeOutputMaterial'); e=nt.nodes.new('ShaderNodeEmission'); e.inputs['Strength'].default_value=forza
    if c: e.inputs['Color'].default_value=(*c,1)
    else:
        a=nt.nodes.new('ShaderNodeVertexColor'); a.layer_name='Col'; nt.links.new(a.outputs['Color'],e.inputs['Color'])
    nt.links.new(e.outputs[0],o.inputs[0]); return m

base=[(a,rng.uniform(0,2*np.pi/SIM),rng.normal(.55,.10)) for a in np.r_[np.linspace(.35,3.0,34),rng.uniform(2.2,3.0,10)]]
fili=[];raggi=[]
for a,p,tau in base:
    alt=.62+rng.normal(0,.03); r=rng.uniform(.0045,.011)
    for k in range(SIM): fili.append(filo(a,p+k*2*np.pi/SIM,tau,alt)); raggi.append(r)
V,F,C=tubi(fili,raggi,5,1.0)
io=oggetto('fili',V,F,C); io.data.materials.append(luce('fili',1.9))

# parole: piccole perle di luce lungo i fili
ico=[];nb=0;Vp=[];Fp=[];Cp=[]
bv=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float); bf=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]])
for g in range(0,len(fili),SIM):
    for idx,s in zip(rng.integers(0,120,5),rng.uniform(.010,.026,5)):
        for k in range(SIM):
            P,rho=fili[g+k]; Vp.append(P[idx]+bv*s); Fp.append(bf+nb); nb+=6
            Cp.append(np.repeat((colore(rho[idx:idx+1]/3.5)*.5+.5)*1.0,6,0))
perle=oggetto('perle',np.concatenate(Vp),np.concatenate(Fp),np.concatenate(Cp)); perle.data.materials.append(luce('perle',5.5))

if MODELLI:
    s=[];r=[]
    for a,p,tau in base[2:34:4]:
        for k in range(SIM): s.append(filo(a,p+k*2*np.pi/SIM,.55,.62,72)); r.append(.022)
    Vs,Fs,_=tubi(s,r,5); o=oggetto('stl',Vs*20,Fs)
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active=o
    bpy.ops.wm.stl_export(filepath=os.path.join(OUT,'claude.stl'),export_selected_objects=True)
    print('STL facce',len(Fs)*2); bpy.data.objects.remove(o)

gira=bpy.data.objects.new('gira',None); col.objects.link(gira); io.parent=gira; perle.parent=gira
gira.location=(0,0,2.75); INCL=bpy.data.objects.new('incl',None); col.objects.link(INCL); INCL.location=(0,0,2.75); INCL.rotation_euler=(math.radians(16),math.radians(-9),0)
gira.parent=INCL; gira.location=(0,0,0)

# mare
bpy.ops.mesh.primitive_plane_add(size=160); mare=bpy.context.object
m=bpy.data.materials.new('mare'); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']
b.inputs['Base Color'].default_value=(.002,.006,.014,1); b.inputs['Roughness'].default_value=.09
no=nt.nodes.new('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=2.2; no.inputs['Detail'].default_value=4
tc=nt.nodes.new('ShaderNodeTexCoord'); mp=nt.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(1,2.6,1)
bu=nt.nodes.new('ShaderNodeBump'); bu.inputs['Strength'].default_value=.22; bu.inputs['Distance'].default_value=.12
L=nt.links; L.new(tc.outputs['Object'],mp.inputs[0]); L.new(mp.outputs[0],no.inputs['Vector']); L.new(no.outputs[0],bu.inputs['Height']); L.new(bu.outputs[0],b.inputs['Normal'])
mare.data.materials.append(m)

# la casa, minuscola: serve a far capire quanto e' grande il resto
class Lista(list):
    tolist=lambda s:list(s)
def solido(n,V,F,mat): o=oggetto(n,np.array(V,float),Lista(F)); o.data.materials.append(mat); return o
legno=bpy.data.materials.new('legno'); legno.use_nodes=True; legno.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.05,.025,.012,1)
cx,cy,s=1.5,-4.3,.15
q=lambda x,y,z:(cx+x*s,cy+y*s,z*s)
solido('corpo',[q(-1,-.8,.1),q(1,-.8,.1),q(1,.8,.1),q(-1,.8,.1),q(-1,-.8,1),q(1,-.8,1),q(1,.8,1),q(-1,.8,1)],[[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],legno)
solido('tetto',[q(-1.25,-1,.95),q(1.25,-1,.95),q(1.25,1,.95),q(-1.25,1,.95),q(0,-1,1.75),q(0,1,1.75)],[[0,4,5,3],[1,2,5,4],[0,1,4],[3,5,2]],legno)
solido('molo',[q(-1.8,-1.6,.1),q(1.8,-1.6,.1),q(1.8,1.2,.1),q(-1.8,1.2,.1)],[[0,1,2,3]],legno)
solido('finestra',[q(-.75,-.82,.25),q(.75,-.82,.25),q(.75,-.82,.85),q(-.75,-.82,.85)],[[0,1,2,3]],luce('finestra',9,(1,.55,.2)))

w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.0009,.0018,.0055,1)
cam=bpy.data.cameras.new('c'); cam.lens=36; co=bpy.data.objects.new('c',cam); col.objects.link(co); sc.camera=co
co.location=(0,-10.2,1.55); tg=bpy.data.objects.new('t',None); col.objects.link(tg); tg.location=(0,0,2.35)
k=co.constraints.new('TRACK_TO'); k.target=tg; k.track_axis='TRACK_NEGATIVE_Z'; k.up_axis='UP_Y'

bpy.ops.preferences.addon_enable(module='cycles') if 'cycles' not in bpy.context.preferences.addons else None
sc.render.engine='CYCLES'; p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='OPTIX'; p.get_devices()
for d in p.devices: d.use=d.type=='OPTIX'
sc.cycles.device='GPU'; sc.cycles.samples=24 if TEST else 72; sc.cycles.use_denoising=True; sc.cycles.denoiser='OPTIX'
sc.cycles.max_bounces=3; sc.render.use_persistent_data=True
LATO=560 if TEST else (800 if ANIMA else 1400)
sc.render.resolution_x=LATO; sc.render.resolution_y=LATO
sc.render.image_settings.file_format='OPEN_EXR'; sc.render.image_settings.color_depth='16'

yy,xx=np.mgrid[0:LATO,0:LATO]; 
def alone(img):
    n=LATO; fx=np.fft.rfftfreq(2*n); fy=np.fft.fftfreq(2*n); f2=fy[:,None]**2+fx[None]**2
    H=0
    for sg,wg in((.0025,.30),(.010,.15),(.035,.085),(.10,.040)): H=H+wg*np.exp(-2*np.pi**2*(sg*n)**2*f2)
    out=np.empty_like(img)
    for c in range(3): out[...,c]=np.fft.irfft2(np.fft.rfft2(np.minimum(img[...,c],7),s=(2*n,2*n))*H,s=(2*n,2*n))[:n,:n]
    return img*.8+out
stars=np.zeros((LATO,LATO)); g2=np.random.default_rng(3)
ns=170; sy=g2.integers(int(LATO*.40),LATO,ns); sx=g2.integers(0,LATO,ns); stars[sy,sx]=g2.uniform(.05,.6,ns)**2
def finisci(exr,dest,fmt):
    im=bpy.data.images.load(exr); im.colorspace_settings.name='Non-Color'
    a=np.empty(LATO*LATO*4,'f'); im.pixels.foreach_get(a); bpy.data.images.remove(im); a=a.reshape(LATO,LATO,4)[...,:3].astype('f8')
    a=a+stars[...,None]*[.8,.9,1.0]*(a.sum(-1,keepdims=True)<.06)
    a=alone(a)*1.05; l=a.max(-1,keepdims=True); a=a*(1/(1+l*.55))*1.35; a=a+np.clip(l-2.2,0,None)*.05
    a=np.clip(a,0,1)**(1/2.2); r=np.hypot(xx/LATO-.5,yy/LATO-.5); a*=(1-.45*np.clip(r-.42,0,1)**1.3)[...,None]
    o=bpy.data.images.new('o',LATO,LATO); o.pixels.foreach_set(np.concatenate([a,np.ones((LATO,LATO,1))],-1).astype('f').ravel())
    o.filepath_raw=dest; o.file_format=fmt; o.save(quality=80) if fmt=='WEBP' else o.save(); bpy.data.images.remove(o)
N=60 if ANIMA else 1
import time; t0=time.time()
for f in range(N):
    gira.rotation_euler=(0,0,(f/N)*2*math.pi/SIM); sc.render.filepath=os.path.join(OUT,'_t.exr')
    bpy.ops.render.render(write_still=True)
    finisci(sc.render.filepath,os.path.join(OUT,f'f{f:03d}.webp' if ANIMA else ('prova.png' if TEST else 'claude.png')),'WEBP' if ANIMA else 'PNG')
print('RENDER',N,round(time.time()-t0,1),'s')
