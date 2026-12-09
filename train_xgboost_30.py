"""Reproduce CSE881's XGBoost using its already-processed sample parquet files."""
import argparse
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from weather import ROOT, TRAIN_FEATURES, MODEL_PATH

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'processed')
    args=parser.parse_args()
    cols=TRAIN_FEATURES+['rain']
    train=pd.read_parquet(args.data_dir/'train_sample.parquet',columns=cols)
    test=pd.read_parquet(args.data_dir/'test_sample.parquet',columns=cols)
    model=XGBClassifier(n_estimators=300,learning_rate=0.1,max_depth=6,subsample=0.8,
                        colsample_bytree=0.8,tree_method='hist',n_jobs=-1,random_state=654)
    model.fit(train[TRAIN_FEATURES],train['rain'].astype(int))
    scores=model.predict_proba(test[TRAIN_FEATURES])[:,1]
    print('ROC-AUC:',roc_auc_score(test['rain'],scores))
    print('Average precision:',average_precision_score(test['rain'],scores))
    model.save_model(str(MODEL_PATH))
    print('Saved:',MODEL_PATH)
