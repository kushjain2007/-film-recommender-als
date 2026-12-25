from data import load_u,split_validation,film_mean_baseline,N_VIEWERS,N_FILMS
from als import run_als,predict,rmse

# Try every (d, lam) on the validation data and keep the best one.
viewers,films,ratings=load_u('data/ml-100k/u1.base')
train,val=split_validation(viewers,films,ratings)
film_mean=film_mean_baseline(train[1],train[2])
print('baseline validation RMSE: %.4f'%rmse(film_mean[val[1]],val[2]))

D_LIST=[2,5,10]
LAM_LIST=[0.1,1,5,10,20]
print('\nvalidation RMSE   '+'  '.join('lam=%-5g'%lam for lam in LAM_LIST))
best=(9,None,None)
for d in D_LIST:
    row=[]
    for lam in LAM_LIST:
        P,Q,_=run_als(*train,N_VIEWERS,N_FILMS,d,lam)
        score=rmse(predict(P,Q,val[0],val[1],film_mean),val[2])
        row.append(score)
        if score<best[0]: best=(score,d,lam)
    print('d=%-3d            '%d+'  '.join('%-9.4f'%s for s in row))
print('\nbest: d=%d lam=%g validation RMSE %.4f'%(best[1],best[2],best[0]))
