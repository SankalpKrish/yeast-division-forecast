import os,pickle,base64
from http.server import HTTPServer,SimpleHTTPRequestHandler
from urllib.parse import parse_qs,urlsplit
from scipy.special import expit
from swain_shape import *
os.chdir(Path(__file__).parent)
torch.set_num_threads(4)
with open('talk/data.pkl','rb') as file:
 cells,probe,scale,a,y,head,limit=pickle.load(file)
net,model=ShapeNet(),HorizonForecast()
for m,p in [(net,'swain-shape-hazard/shape_model'),(model,'swain-hazard/raw_pos002_2')]:
 m.load_state_dict(torch.load('results/'+p+'.pt',map_location='cpu',weights_only=True)['weights'])
 m.eval()
def png(arr):
 b=io.BytesIO()
 Image.fromarray(arr.astype('uint8')).save(b,'PNG')
 return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
@torch.inference_mode()
def run(cell,frame,rate,contrast):
 frames,rows=cells[cell]
 i=frame-rows[0][0]
 assert 0<=i<len(rows)
 n=len(frames)-len(rows)-6+i+1
 f=((frames[:n].float()-128)*contrast+128).clamp(0,255).byte()
 t=dict(frames=f,target=torch.arange(n)-n+1,start=0,end=1)
 x=shape_features(net,[t],1,True)
 s=np.array([predict_horizon(model,[t],1)[0],probe.predict_proba(x)[0,1]])
 z=scale.transform(logit(s.clip(1e-5,1-1e-5))[None,:])
 score=head.predict_proba(z)[0,1]
 loss=[]
 if rate:
  w=np.zeros(3)
  X=np.c_[a,np.ones(len(a))]
  for _ in range(25):
   w-=rate*(X.T@(expit(X@w)-y)+np.r_[w[:2]/.03,0])/len(y)
   loss.append(float(np.mean(np.logaddexp(0,X@w)-y*(X@w))))
  score=expit(np.r_[z[0],1]@w)
 m,b=masks(net,f[-1:])[0]
 return dict(images=[png(k.numpy()) for k in f[-15::2,1]],mask=png(np.stack([b,m,m*.8],2)*255),scores=[*s,score],event=rows[i][1],loss=loss,ratio=x[0,2],limit=limit)
class Handler(SimpleHTTPRequestHandler):
 def __init__(self,*args,**kwargs):super().__init__(*args,directory='talk',**kwargs)
 def do_GET(self):
  u=urlsplit(self.path)
  if u.path not in ['/info','/run']:
   if u.path.endswith('.pkl'):return self.send_error(404)
   return super().do_GET()
  try:
   q=parse_qs(u.query)
   data={k:[r[0][0],r[-1][0]] for k,(_,r) in cells.items()} if u.path=='/info' else run(*(fn(q[key][0]) for key,fn in zip('cfrx',[int,int,float,float])))
   body=json.dumps(data).encode()
  except Exception as e:return self.send_error(400,str(e))
  self.send_response(200)
  self.send_header('Content-Type','application/json')
  self.send_header('Cache-Control','no-store')
  self.end_headers()
  self.wfile.write(body)
HTTPServer(('127.0.0.1',8765),Handler).serve_forever()
