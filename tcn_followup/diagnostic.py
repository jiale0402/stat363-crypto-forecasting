"""Describe time, asset and scale changes in the original frozen forecasts."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'split_benchmark'))
from data import CACHE,info,labels
from score import moment_cube,correlation
def diagnostic(out):
    assets=[]; months=[]; attribution=[]
    for segment in ['validation','test']:
        dates,cube,counts=moment_cube(segment)
        cal=pd.to_datetime(dates,unit='D',utc=True).strftime('%Y-%m').to_numpy()
        for period in np.unique(cal):
            s=cube[cal==period].sum(axis=(0,1))
            months.append([segment,period,counts[cal==period].sum(),correlation(s,0),correlation(s,1)])
        m=cube.sum(0); pooled=m.sum(0)
        for i,item in enumerate(m):
            w,y,g,n,yy,gg,nn,yg,yn,gn=item
            sy=np.sqrt(yy/w-(y/w)**2);sg=np.sqrt(gg/w-(g/w)**2);sn=np.sqrt(nn/w-(n/w)**2)
            assets.append([segment,i,info()['names'][i],counts[:,i].sum(),correlation(item,0),correlation(item,1),sy,sg,sn,sg/sy,sn/sy,g/w,n/w])
            # Leave-one-asset-out pooled correlations.
            rem=pooled-item
            attribution.append([segment,i,correlation(rem,0),correlation(rem,1),correlation(rem,1)-correlation(rem,0)])
    month=pd.DataFrame(months,columns=['period','month','rows','GABA','TCN']);month['TCN_minus_GABA']=month.TCN-month.GABA
    asset=pd.DataFrame(assets,columns=['period','asset_id','asset','rows','GABA','TCN','target_sd','GABA_sd','TCN_sd','GABA_relative_sd','TCN_relative_sd','GABA_mean','TCN_mean'])
    month.to_csv(out/'old_monthly.csv',index=False);asset.to_csv(out/'old_assets.csv',index=False)
    loo=pd.DataFrame(attribution,columns=['period','asset_id','GABA','TCN','TCN_minus_GABA'])
    loo.to_csv(out/'old_leave_one_asset_out.csv',index=False)
    print(month.round(4).to_string(index=False))
    print(asset.round(4).to_string(index=False))
    print(loo[loo.period=='test'].round(4).to_string(index=False))
if __name__=='__main__':diagnostic(HERE)
