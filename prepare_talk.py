from swain_shape import *
torch.set_num_threads(4)
tracks,rows=stage_tracks(Path('../tmp/detecdiv/swain_timeseries.zip'))
net=ShapeNet()
net.load_state_dict(torch.load('results/swain-shape-hazard/shape_model.pt',map_location='cpu',weights_only=True)['weights'])
x=shape_features(net,tracks,len(rows),True)
import pickle
view,tr,ref,test=list(split_rows(rows))[1]
model=HorizonForecast()
model.load_state_dict(torch.load(f'results/swain-hazard/{view}.pt',map_location='cpu',weights_only=True)['weights'])
model.eval()
y=np.array([r['label'] for r in rows],bool)
probe=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=7,min_samples_leaf=90,l2_regularization=8,random_state=SEED,early_stopping=False).fit(x[tr],y[tr])
z=np.column_stack([logit(np.clip(a,1e-5,1-1e-5)) for a in (predict_horizon(model,tracks,len(rows)),probe.predict_proba(x)[:,1])])
scale=StandardScaler().fit(z[ref])
a=scale.transform(z[ref])
head=LogisticRegression(C=.03).fit(a,y[ref])
limit=cutoff(y[ref],head.predict_proba(a)[:,1])
print(limit)
cells={}
for t in tracks:
 if t['start'] in test:
  rr=rows[t['start']:t['end']]
  cells[int(rr[0]['mother'])]=(t['frames'].clone(),[(int(r['last_frame']),int(r['event'])) for r in rr])
with open('talk/data.pkl','wb') as f: pickle.dump((cells,probe,scale,a,y[ref],head,limit),f)
for i,(frames,_) in cells.items():
 for j in range(0,min(len(frames),75),5):
  Image.fromarray(frames[j,1].numpy()).save(f'talk/{i}-{j}.png')
