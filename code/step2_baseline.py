from data import load_u,split_validation,film_mean_baseline
from als import rmse

# Baseline on the validation data (u1.test is not touched).
viewers,films,ratings=load_u('data/ml-100k/u1.base')
train,val=split_validation(viewers,films,ratings)
film_mean=film_mean_baseline(train[1],train[2])
print('train ratings:',len(train[2]),' validation ratings:',len(val[2]))
print('baseline (film mean) validation RMSE: %.4f'%rmse(film_mean[val[1]],val[2]))
