| quantity | paper | recomputed | match(tol 2%) |
|---|---|---|---|
| stations after filter | 18 | 18 | YES |
| windows final | 4856 | 4853 | YES |
| test windows | 634 | 618 | NO |
| RF RMSE | 0.827 | 0.8651 | NO |
| XGB RMSE | 0.777 | 0.8286 | NO |
| LGBM RMSE | 0.763 | 0.8157 | NO |
| RF MAE | 0.546 | 0.5644 | NO |
| XGB MAE | 0.501 | 0.5004 | YES |
| LGBM MAE | 0.484 | 0.5058 | NO |
| RF R2 | 0.856 | 0.8502 | YES |
| XGB R2 | 0.872 | 0.8625 | YES |
| LGBM R2 | 0.877 | 0.8668 | YES |
| PICP (RF) | 0.973 | 0.9595 | YES |
| MPIW (RF) | 3.155 | 2.877 | NO |
| ECE (RF) | 0.262 | 0.2857 | NO |
| NRS (RF) | 0.362 | 0.3339 | NO |
| naive PICP | 0.976 | 0.9693 | YES |
| naive width | 3.309 | 3.256 | YES |
| width gain % | 4.7 | 11.64 | NO |
| risk HIGH % | 77.3 | 79.77 | NO |
| risk MODERATE % | 18.9 | 17.31 | NO |
| risk LOW % | 3.8 | 2.913 | NO |
| sigma D_tune (0.472) | 0.472 | 0.4732 | YES |
| sigma test (0.844) | 0.844 | 0.8306 | YES |
| OOD rate % | 15.6 | 20.71 | NO |
| MAE OOD | 1.06 | 0.9293 | NO |
| MAE in-dist | 0.451 | 0.469 | NO |
| OOD residual p (Welch t) | 1.7e-07 | 3.975e-06 | NO |
| % OOD that are HIGH risk | 98.99 | 96.88 | NO |
| % non-OOD that are HIGH risk | 73.27 | 75.31 | NO |
| decisions changed by reliability % | 8.99 | 8.576 | NO |
| interp holdout MAE | 0.37 | 0.3552 | NO |
| XGB ensemble sigma max (D_cal) | 0.0 | 5.331e-07 | YES |