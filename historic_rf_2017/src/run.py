from pathlib import Path
import hashlib, json, sys, platform, zipfile
import pandas as pd
import numpy as np
import sklearn, joblib
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from matplotlib.figure import Figure
from forest import make_forest

root = Path(__file__).resolve().parents[1]
out = root / 'outputs'
fig = out / 'figures'
fig.mkdir(parents=True,exist_ok=True)

CHECKSUMS = {
    "data/CID_testset.txt": "226e919e7257f5c0397ea8eb882d4666794065614731acb3fa88af07db184760",
    "data/TrainSet.txt": "ae43841013a9c5ecb3975953b85e5965663d416d2445178e86ad577d907575a0",
    "data/leaderboard_set.txt": "d23c1d618833b2c4c8badfac5d24fbef6b508eb24edff1b055a3b1218e6ed1a5",
    "data/CID_leaderboard.txt": "f7a8d0e2c30a087b55ec6c13bcec487944f8a78cf5b7d0abbad7dbf8b28eab5b",
    "data/TestSet.txt": "1471bc68d410ea9452630162e623e91d537e030ac0d25ede81e6574e5609dce2",
    "data/molecular_descriptors_data.txt": "4e602a8a4351b1c779394eeddff7e367c2ff9705c2a0fd47037ce53953f2dbe6",
    "src/original/fit2.py": "fe4fb64390fdb62c1f03da020a12428fdd3bbeb7e1caab18322e58b62cf71128",
    "src/original/params.py": "89c295d434f3aa4928e16f0951ced205f31e089bb47ad93ae9054f5f97434480",
    "src/original/loading.py": "bd7f9c1e1e0dec377b48dd9737ef20e1930a87bdca36fe76a541269983c9d373"
}

def read_data():
    for name, digest in CHECKSUMS.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Changed source file: {name}. Extract a fresh copy.')
    def read(name):
        return pd.read_csv(root/'data'/(name+'.txt'),sep='\t',encoding='latin1')
    def ratings(name):
        d=read(name)
        assert d.columns[6:][4]=='FRUIT'
        d=d[d.Intensity.str.strip()=='high']
        return d.groupby(['Compound Identifier','subject #']).FRUIT.mean().groupby(level=0).mean()
    train=ratings('TrainSet')
    test=ratings('TestSet')
    lb=read('leaderboard_set')
    valid=lb[lb.descriptor=='FRUIT'].groupby('#oID').value.mean()
    x=read('molecular_descriptors_data').set_index('CID')
    assert x.shape==(476,4869) and x.index.is_unique
    assert set(test.index)==set(np.loadtxt(root/'data/CID_testset.txt',dtype=int))
    assert set(valid.index)==set(np.loadtxt(root/'data/CID_leaderboard.txt',dtype=int))
    y=pd.concat([train,valid,test],verify_integrity=True).rename('observed')
    assert [len(train),len(valid),len(test)]==[338,69,69]
    assert set(x.index)==set(y.index) and y.between(0,100).all()
    part=pd.DataFrame({'observed':y,'split':['train']*338+['leaderboard']*69+['test']*69})
    part.index.name='CID'
    part.to_csv(out/'partition.csv')
    return x.loc[y.index],part

def fit(x,part):
    ids=part.index[part.split=='train']
    model=make_pipeline(SimpleImputer(strategy='median'),make_forest())
    model.fit(x.loc[ids],part.loc[ids,'observed'])
    joblib.dump(model,out/'historic_rf_model.joblib',compress=3)
    names=model[0].get_feature_names_out()
    fi=pd.DataFrame({'descriptor':names,'importance':model[-1].feature_importances_})
    fi=fi.sort_values('importance',ascending=False)
    fi.to_csv(out/'feature_importance.csv',index=False)
    return model,fi

def evaluate(model,x,part):
    rows=[]
    avg=part.loc[part.split=='train','observed'].mean()
    for split in ['leaderboard','test']:
        p=part.loc[part.split==split].copy()
        p['predicted']=model.predict(x.loc[p.index])
        p['error']=p.predicted-p.observed
        p['absolute_error']=p.error.abs()
        p.to_csv(out/f'{split}_predictions.csv')
        for name,z in [('Random Forest',p.predicted),('Training mean',np.full(len(p),avg))]:
            y=p.observed
            rows.append(dict(split=split,model=name,n=len(y),pearson_r=np.corrcoef(y,z)[0,1] if np.ptp(np.asarray(z)) else np.nan,
                             MAE=mean_absolute_error(y,z),RMSE=np.sqrt(mean_squared_error(y,z)),R2=r2_score(y,z)))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/'metrics.csv',index=False)
    metrics[metrics.split=='test'].to_csv(out/'test_metrics.csv',index=False)
    p.sort_values('absolute_error',ascending=False).to_csv(out/'error_analysis.csv')
    return metrics,p

def plots(p,fi):
    f=Figure(figsize=(10,4.4),layout='constrained')
    a,b=f.subplots(1,2)
    lim=max(p.observed.max(),p.predicted.max())+2
    a.plot([0,lim],[0,lim],'--',color='gray')
    a.scatter(p.observed,p.predicted,color='#087e80',alpha=.8)
    a.set(xlabel='Observed mean FRUIT rating',ylabel='Predicted rating',title='DREAM  |  69 test molecules')
    b.scatter(p.predicted,p.error,color='#305883',alpha=.8)
    b.axhline(0,color='gray',ls='--')
    b.set(xlabel='Predicted rating',ylabel='Predicted minus observed',title='Prediction errors')
    f.savefig(fig/'test_plots.png',dpi=160)
    f=Figure(figsize=(8,4.6),layout='constrained')
    a=f.subplots()
    top=fi.head(12).iloc[::-1]
    a.barh(top.descriptor,top.importance,color='#087e80')
    a.set(title='FRUIT rating  |  Leading molecular descriptors',xlabel='Random Forest impurity importance')
    f.savefig(fig/'feature_importance.png',dpi=160)

def finish(model):
    info=dict(source='dream-olfaction/olfaction-prediction@fb47cb343cdfd5cd8b06b33161dfa8b82c0319c6',
              target='Mean high-concentration FRUIT rating, available subjects',train=338,leaderboard=69,test=69,
              python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,
              forest=model[-1].get_params(),features=len(model[0].get_feature_names_out()))
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
    dest=root/'dream_2017_results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and not any(s.startswith('.') for s in f.relative_to(out).parts):
                z.write(f,f.relative_to(root))
    print('Saved',dest)

if __name__=='__main__':
    x,part=read_data()
    print('Training on 338 molecules...',flush=True)
    model,fi=fit(x,part)
    metrics,p=evaluate(model,x,part)
    print(metrics.to_string(index=False))
    plots(p,fi)
    finish(model)
