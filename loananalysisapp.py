import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
with open(Path(__file__).with_name('loananalysis_model.pkl'),'rb') as f:
    bundle=pickle.load(f)
st.title('Loan approval and lender matching')
row={}
for k,v in bundle['defaults'].items():
    if k == 'Ever_Bankrupt_or_Foreclose':
        row[k] = st.selectbox(k, [0, 1], index=int(v))
    else:
        row[k]=st.number_input(k,value=float(v))
for k,v in bundle['categories'].items():
    if k!='Lender': row[k]=st.selectbox(k,v)
if st.button('Compare lenders'):
    results=[]
    for lender,payout in {'A':250,'B':350,'C':150}.items():
        row['Lender']=lender
        raw=pd.DataFrame([row])
        for k,v in bundle['categories'].items(): raw[k]=pd.Categorical(raw[k],categories=v)
        x=pd.get_dummies(raw,drop_first=True).reindex(columns=bundle['columns'],fill_value=0).astype(float)
        prob=bundle['model'].predict_proba(x)[0,1]
        results.append({'Lender':lender,'Approval probability':prob,'Expected payout':prob*payout})
    result=pd.DataFrame(results).sort_values('Expected payout',ascending=False)
    st.dataframe(result)
    st.write('Recommended lender:',result.iloc[0]['Lender'])
    st.caption('Model estimates, not guaranteed approvals.')
