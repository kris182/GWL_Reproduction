| quantity | paper | recomputed | match(tol 2%) |
|---|---|---|---|
| stations after filter | 18 | 18 | YES |
| windows final | 4856 | 4853 | YES |
| test windows | 634 | 618 | NO |
| RF RMSE | 0.827 | 0.8651 | NO |
| XGB RMSE | 0.777 | 0.8214 | NO |
| LGBM RMSE | 0.763 | 0.8204 | NO |
| RF R2 | 0.856 | 0.8502 | YES |
| XGB R2 | 0.872 | 0.8649 | YES |
| LGBM R2 | 0.877 | 0.8652 | YES |
| PICP (RF) | 0.973 | 0.9595 | YES |
| MPIW (RF) | 3.155 | 2.877 | NO |
| ECE (RF) | 0.262 | 0.2857 | NO |
| NRS (RF) | 0.362 | 0.3339 | NO |
| naive PICP | 0.976 | 0.9693 | YES |
| naive width | 3.309 | 3.256 | YES |
| width gain % | 4.7 | 11.64 | NO |
| risk low % | 77.3 | 2.913 | NO |
| risk medium % | 18.9 | 17.31 | NO |
| risk high % | 3.8 | 79.77 | NO |
| sigma ref (0.472) | 0.472 | 0.7899 | NO |
| sigma test (0.844) | 0.844 | 0.8306 | YES |
| OOD rate % | 15.6 | 20.71 | NO |
| MAE OOD | 1.06 | 0.9293 | NO |
| MAE in-dist | 0.451 | 0.469 | NO |
| OOD MWU p | 1.7e-07 | 3.975e-06 | NO |
| OOD coverage % | 98.99 | 91.41 | NO |
| decision change % | 8.99 | 20.55 | NO |
| interp holdout MAE | 0.37 | 0.3552 | NO |