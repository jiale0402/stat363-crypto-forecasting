"""Summarize matched full-split training and validation learning curves."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from revised import HERE,BUILD,target_parameters
from data import info,labels

OUT=HERE/'result'
def analyze():
    paths=sorted((HERE/'replay').glob('*.csv'))
    assert len(paths)==14
    old=pd.concat([pd.read_csv(p) for p in paths]);old['version']='old'
    new=pd.concat([pd.read_csv(p) for p in sorted(BUILD.glob('curves-*.csv'))]);new['version']='new'
    frame=pd.concat([old,new],ignore_index=True)
    ty=labels('train');vy=labels('validation')
    scales={'old':np.nanstd(ty,axis=0),'new':target_parameters(ty)[1]}
    zeros={'train':np.nansum(ty**2,axis=0),'validation':np.nansum(vy**2,axis=0)}
    weight=np.asarray(info()['weights'])
    frame['weighted_n']=frame.rows*weight[frame.asset]
    frame['wse']=[r.weighted_n*r.mse*float(scales[r.version][r.asset])**2 for r in frame.itertuples()]
    frame['zerosse']=[weight[r.asset]*zeros[r.segment][r.asset] for r in frame.itertuples()]
    frame['wobjective']=frame.objective*frame.weighted_n
    frame['family']=np.where(frame.version=='new','Revised Huber',np.where(frame.robust,'Original Huber','Original MSE'))
    grouped=frame.groupby(['version','epoch','segment'])[['wse','zerosse']].sum().reset_index()
    grouped['mse_ratio']=grouped.wse/grouped.zerosse
    obj=frame.groupby(['family','epoch','segment'])[['wobjective','weighted_n']].sum().reset_index()
    obj['loss']=obj.wobjective/obj.weighted_n
    frame.to_csv(OUT/'all_learning_curves.csv',index=False)
    grouped.to_csv(OUT/'relative_mse.csv',index=False);obj.to_csv(OUT/'objective_loss.csv',index=False)
    print(grouped.pivot(index=['version','epoch'],columns='segment',values='mse_ratio').round(6))
    print(obj.pivot(index=['family','epoch'],columns='segment',values='loss').round(6))
    error=(old.replay_val_ratio.dropna()-1).abs()
    print('Absolute relative replay error; median, max',error.median(),error.max())
    return grouped,obj

if __name__ == '__main__':
    analyze()
