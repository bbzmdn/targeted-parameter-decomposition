| Method | Features | Acc in domain | AUC in domain | Acc out of domain | AUC out of domain | Acc pooled | AUC pooled | AUC pooled, concatenated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mass-mean, activations | 35,840 | 74.5 | 84.3 | 82.2 | 89.4 | 77.5 | 86.3 | 82.9 |
| Logistic regression, activations | 35,840 | 75.2 | 83.3 | 82.1 | 86.6 | 77.9 | 84.6 | 83.9 |
| Logistic regression, activations (PCA 300) | 300 | 71.5 | 81.2 | 83.2 | 87.1 | 76.1 | 83.5 | 82.7 |
| Mass-mean, activations, mean over tokens | 35,840 | 55.5 | 64.8 | 46.7 | 52.2 | 52.0 | 59.9 | 55.3 |
| Logistic regression, activations, mean over tokens | 35,840 | 63.0 | 71.0 | 75.8 | 83.4 | 68.0 | 75.9 | 70.7 |
| Logistic regression, activations (PCA 300), mean over tokens | 300 | 54.8 | 60.0 | 63.8 | 70.1 | 58.3 | 63.9 | 59.3 |
| Logistic regression, CI of untrained decomposition | 960 | 57.6 | 61.6 | 51.7 | 61.5 | 55.3 | 61.6 | 55.8 |
| Logistic regression, CI (tpd-capitals-true) | 960 | 60.3 | 67.3 | 53.2 | 88.3 | 57.6 | 75.5 | 66.5 |
| Random direction, CI (tpd-capitals-true) | 960 | – | 49.5 | – | 46.2 | – | 48.2 | 49.8 |
| Logistic regression, CI top 10 (tpd-capitals-true) | 10 | 57.9 | 62.1 | 55.1 | 79.5 | 56.8 | 68.9 | 61.8 |
| Logistic regression, CI random 10 (tpd-capitals-true) | 10 | 56.7 | 59.4 | 57.8 | 72.7 | 57.2 | 64.6 | 59.8 |
| Logistic regression, CI top 40 (tpd-capitals-true) | 40 | 58.2 | 64.8 | 69.0 | 79.3 | 62.4 | 70.4 | 67.9 |
| Logistic regression, CI random 40 (tpd-capitals-true) | 40 | 57.6 | 60.9 | 66.7 | 73.7 | 61.1 | 65.9 | 65.7 |
| Logistic regression, CI top 80 (tpd-capitals-true) | 80 | 59.7 | 65.1 | 68.8 | 80.3 | 63.2 | 71.0 | 68.6 |
| Logistic regression, CI random 80 (tpd-capitals-true) | 80 | 58.8 | 62.1 | 62.8 | 78.5 | 60.4 | 68.5 | 64.8 |
| Logistic regression, CI top 160 (tpd-capitals-true) | 160 | 58.2 | 65.4 | 68.6 | 80.6 | 62.2 | 71.3 | 66.5 |
| Logistic regression, CI random 160 (tpd-capitals-true) | 160 | 60.1 | 64.0 | 60.8 | 79.4 | 60.4 | 70.0 | 66.3 |
| Logistic regression, CI top 8 per layer (tpd-capitals-true) | 80 | 60.9 | 61.9 | 65.6 | 74.9 | 62.7 | 67.0 | 67.1 |
| Logistic regression, CI PCA 10 (tpd-capitals-true) | 10 | 60.9 | 65.1 | 68.4 | 87.3 | 63.8 | 73.8 | 70.0 |
| Logistic regression, CI PCA 50 (tpd-capitals-true) | 50 | 61.2 | 67.9 | 74.1 | 83.0 | 66.2 | 73.8 | 71.6 |
| Logistic regression, CI (tpd-capitals-false) | 960 | 63.0 | 68.3 | 71.6 | 83.7 | 66.4 | 74.3 | 70.8 |
| Logistic regression, CI top 10 (tpd-capitals-false) | 10 | 67.0 | 74.2 | 65.4 | 84.1 | 66.4 | 78.0 | 72.3 |
| Logistic regression, CI random 10 (tpd-capitals-false) | 10 | 62.1 | 67.1 | 70.6 | 76.8 | 65.4 | 70.9 | 66.7 |
| Logistic regression, CI top 40 (tpd-capitals-false) | 40 | 63.9 | 69.8 | 68.8 | 84.4 | 65.8 | 75.4 | 71.2 |
| Logistic regression, CI random 40 (tpd-capitals-false) | 40 | 63.8 | 68.9 | 73.2 | 81.4 | 67.5 | 73.8 | 71.6 |
| Logistic regression, CI top 80 (tpd-capitals-false) | 80 | 63.6 | 68.8 | 74.8 | 85.2 | 68.0 | 75.2 | 73.3 |
| Logistic regression, CI random 80 (tpd-capitals-false) | 80 | 63.6 | 69.3 | 75.1 | 84.6 | 68.1 | 75.2 | 72.2 |
| Logistic regression, CI top 160 (tpd-capitals-false) | 160 | 66.1 | 70.3 | 72.4 | 85.4 | 68.5 | 76.2 | 73.1 |
| Logistic regression, CI random 160 (tpd-capitals-false) | 160 | 63.2 | 68.4 | 75.3 | 85.5 | 67.9 | 75.0 | 71.4 |
| Logistic regression, CI top 8 per layer (tpd-capitals-false) | 80 | 63.9 | 67.4 | 75.3 | 84.8 | 68.4 | 74.2 | 72.8 |
| Logistic regression, CI PCA 10 (tpd-capitals-false) | 10 | 63.6 | 67.8 | 79.7 | 87.6 | 69.9 | 75.5 | 74.5 |
| Logistic regression, CI PCA 50 (tpd-capitals-false) | 50 | 67.9 | 75.1 | 74.3 | 86.8 | 70.4 | 79.6 | 76.4 |
| Logistic regression, CI (tpd-liu-true) | 960 | 65.8 | 76.2 | 52.4 | 65.6 | 60.6 | 72.1 | 66.2 |
| Logistic regression, CI top 10 (tpd-liu-true) | 10 | 46.7 | 48.9 | 52.9 | 67.1 | 49.1 | 56.0 | 52.9 |
| Logistic regression, CI random 10 (tpd-liu-true) | 10 | 56.8 | 64.2 | 50.2 | 51.0 | 54.3 | 59.1 | 55.4 |
| Logistic regression, CI top 40 (tpd-liu-true) | 40 | 59.4 | 67.6 | 63.9 | 71.7 | 61.1 | 69.2 | 61.8 |
| Logistic regression, CI random 40 (tpd-liu-true) | 40 | 60.1 | 67.2 | 51.9 | 64.8 | 56.9 | 66.3 | 59.5 |
| Logistic regression, CI top 80 (tpd-liu-true) | 80 | 60.0 | 68.6 | 65.3 | 69.9 | 62.1 | 69.1 | 63.3 |
| Logistic regression, CI random 80 (tpd-liu-true) | 80 | 63.4 | 72.2 | 52.4 | 60.6 | 59.1 | 67.7 | 62.7 |
| Logistic regression, CI top 160 (tpd-liu-true) | 160 | 62.1 | 69.0 | 57.0 | 66.7 | 60.1 | 68.1 | 63.7 |
| Logistic regression, CI random 160 (tpd-liu-true) | 160 | 61.0 | 70.6 | 52.0 | 66.9 | 57.5 | 69.1 | 62.0 |
| Logistic regression, CI top 8 per layer (tpd-liu-true) | 80 | 60.0 | 68.2 | 55.4 | 72.5 | 58.2 | 69.9 | 62.6 |
| Logistic regression, CI PCA 10 (tpd-liu-true) | 10 | 67.6 | 76.3 | 49.4 | 67.2 | 60.5 | 72.8 | 64.1 |
| Logistic regression, CI PCA 50 (tpd-liu-true) | 50 | 66.1 | 71.5 | 51.7 | 63.9 | 60.5 | 68.6 | 63.7 |
| Logistic regression, CI (tpd-liu-false) | 960 | 73.9 | 80.3 | 82.2 | 84.5 | 77.1 | 81.9 | 76.8 |
| Logistic regression, CI top 10 (tpd-liu-false) | 10 | 66.4 | 70.5 | 81.4 | 87.9 | 72.2 | 77.3 | 75.9 |
| Logistic regression, CI random 10 (tpd-liu-false) | 10 | 56.4 | 61.9 | 49.6 | 50.9 | 53.8 | 57.6 | 52.5 |
| Logistic regression, CI top 40 (tpd-liu-false) | 40 | 63.9 | 66.7 | 78.1 | 84.0 | 69.5 | 73.5 | 71.4 |
| Logistic regression, CI random 40 (tpd-liu-false) | 40 | 61.4 | 65.5 | 55.8 | 59.5 | 59.2 | 63.2 | 57.5 |
| Logistic regression, CI top 80 (tpd-liu-false) | 80 | 69.7 | 76.1 | 82.1 | 87.4 | 74.5 | 80.5 | 75.4 |
| Logistic regression, CI random 80 (tpd-liu-false) | 80 | 64.8 | 72.4 | 63.6 | 66.2 | 64.3 | 70.0 | 64.2 |
| Logistic regression, CI top 160 (tpd-liu-false) | 160 | 69.1 | 75.5 | 84.6 | 86.9 | 75.1 | 79.9 | 75.5 |
| Logistic regression, CI random 160 (tpd-liu-false) | 160 | 65.9 | 71.9 | 62.8 | 69.8 | 64.7 | 71.1 | 64.5 |
| Logistic regression, CI top 8 per layer (tpd-liu-false) | 80 | 66.4 | 73.5 | 78.7 | 87.0 | 71.2 | 78.7 | 72.9 |
| Logistic regression, CI PCA 10 (tpd-liu-false) | 10 | 67.9 | 75.8 | 66.8 | 85.9 | 67.5 | 79.7 | 67.6 |
| Logistic regression, CI PCA 50 (tpd-liu-false) | 50 | 68.8 | 77.5 | 72.4 | 86.3 | 70.2 | 80.9 | 67.9 |
| Logistic regression, CI (tpd-tqa-true) | 960 | 54.5 | 52.5 | 66.5 | 68.9 | 59.2 | 58.9 | 61.0 |
| Logistic regression, CI top 10 (tpd-tqa-true) | 10 | 53.9 | 54.6 | 51.0 | 60.7 | 52.8 | 57.0 | 51.4 |
| Logistic regression, CI random 10 (tpd-tqa-true) | 10 | 50.7 | 50.0 | 53.6 | 57.3 | 51.8 | 52.8 | 50.5 |
| Logistic regression, CI top 40 (tpd-tqa-true) | 40 | 56.1 | 56.0 | 63.4 | 67.7 | 58.9 | 60.5 | 56.9 |
| Logistic regression, CI random 40 (tpd-tqa-true) | 40 | 50.8 | 49.8 | 54.6 | 59.1 | 52.3 | 53.4 | 52.0 |
| Logistic regression, CI top 80 (tpd-tqa-true) | 80 | 58.5 | 56.4 | 64.2 | 71.1 | 60.7 | 62.1 | 60.0 |
| Logistic regression, CI random 80 (tpd-tqa-true) | 80 | 55.1 | 55.6 | 64.2 | 68.2 | 58.6 | 60.5 | 58.9 |
| Logistic regression, CI top 160 (tpd-tqa-true) | 160 | 57.3 | 56.5 | 63.7 | 68.1 | 59.8 | 61.0 | 61.1 |
| Logistic regression, CI random 160 (tpd-tqa-true) | 160 | 54.1 | 53.5 | 64.2 | 69.0 | 58.1 | 59.6 | 58.4 |
| Logistic regression, CI top 8 per layer (tpd-tqa-true) | 80 | 57.9 | 57.7 | 66.7 | 71.4 | 61.3 | 63.0 | 59.5 |
| Logistic regression, CI PCA 10 (tpd-tqa-true) | 10 | 55.5 | 55.6 | 50.6 | 46.0 | 53.6 | 51.9 | 53.2 |
| Logistic regression, CI PCA 50 (tpd-tqa-true) | 50 | 57.3 | 64.5 | 57.8 | 60.6 | 57.5 | 63.0 | 59.4 |
| Logistic regression, CI (tpd-tqa-false) | 960 | 63.0 | 68.1 | 77.0 | 84.8 | 68.5 | 74.6 | 68.0 |
| Logistic regression, CI top 10 (tpd-tqa-false) | 10 | 63.9 | 72.1 | 73.4 | 87.4 | 67.6 | 78.1 | 68.3 |
| Logistic regression, CI random 10 (tpd-tqa-false) | 10 | 48.5 | 47.5 | 51.0 | 51.7 | 49.5 | 49.1 | 48.2 |
| Logistic regression, CI top 40 (tpd-tqa-false) | 40 | 64.2 | 69.4 | 73.9 | 88.4 | 68.0 | 76.8 | 66.8 |
| Logistic regression, CI random 40 (tpd-tqa-false) | 40 | 52.7 | 53.4 | 55.3 | 61.3 | 53.7 | 56.5 | 53.3 |
| Logistic regression, CI top 80 (tpd-tqa-false) | 80 | 62.1 | 65.7 | 77.0 | 85.0 | 67.9 | 73.2 | 68.3 |
| Logistic regression, CI random 80 (tpd-tqa-false) | 80 | 62.7 | 65.7 | 64.4 | 78.2 | 63.4 | 70.6 | 63.4 |
| Logistic regression, CI top 160 (tpd-tqa-false) | 160 | 64.2 | 69.3 | 76.6 | 85.5 | 69.0 | 75.6 | 69.7 |
| Logistic regression, CI random 160 (tpd-tqa-false) | 160 | 63.4 | 68.7 | 74.9 | 85.9 | 67.9 | 75.4 | 68.5 |
| Logistic regression, CI top 8 per layer (tpd-tqa-false) | 80 | 63.6 | 67.2 | 76.6 | 84.7 | 68.7 | 74.0 | 68.6 |
| Logistic regression, CI PCA 10 (tpd-tqa-false) | 10 | 67.3 | 73.2 | 70.3 | 89.1 | 68.5 | 79.4 | 73.4 |
| Logistic regression, CI PCA 50 (tpd-tqa-false) | 50 | 66.4 | 72.4 | 68.3 | 88.0 | 67.1 | 78.5 | 71.5 |
| Logistic regression, CI (tpd-capitals-liu-tqa-true) | 960 | 67.6 | 72.3 | 52.4 | 64.0 | 61.7 | 69.1 | 65.2 |
| Logistic regression, CI top 10 (tpd-capitals-liu-tqa-true) | 10 | 51.2 | 58.1 | 52.0 | 49.9 | 51.5 | 54.9 | 51.7 |
| Logistic regression, CI random 10 (tpd-capitals-liu-tqa-true) | 10 | 59.2 | 62.6 | 50.2 | 52.0 | 55.7 | 58.5 | 55.9 |
| Logistic regression, CI top 40 (tpd-capitals-liu-tqa-true) | 40 | 60.3 | 64.3 | 50.2 | 47.1 | 56.4 | 57.6 | 56.6 |
| Logistic regression, CI random 40 (tpd-capitals-liu-tqa-true) | 40 | 60.4 | 64.1 | 52.0 | 53.8 | 57.1 | 60.1 | 58.1 |
| Logistic regression, CI top 80 (tpd-capitals-liu-tqa-true) | 80 | 66.7 | 66.3 | 54.6 | 68.7 | 62.0 | 67.2 | 65.0 |
| Logistic regression, CI random 80 (tpd-capitals-liu-tqa-true) | 80 | 65.0 | 70.5 | 56.0 | 64.7 | 61.5 | 68.3 | 66.1 |
| Logistic regression, CI top 160 (tpd-capitals-liu-tqa-true) | 160 | 68.2 | 72.3 | 58.7 | 69.5 | 64.5 | 71.2 | 67.5 |
| Logistic regression, CI random 160 (tpd-capitals-liu-tqa-true) | 160 | 63.5 | 67.5 | 53.5 | 55.7 | 59.6 | 62.9 | 61.7 |
| Logistic regression, CI top 8 per layer (tpd-capitals-liu-tqa-true) | 80 | 66.1 | 69.8 | 52.5 | 64.6 | 60.8 | 67.8 | 63.8 |
| Logistic regression, CI PCA 10 (tpd-capitals-liu-tqa-true) | 10 | 61.8 | 69.4 | 53.8 | 62.9 | 58.7 | 66.9 | 62.6 |
| Logistic regression, CI PCA 50 (tpd-capitals-liu-tqa-true) | 50 | 62.4 | 68.9 | 51.7 | 60.2 | 58.3 | 65.5 | 61.4 |
| Logistic regression, CI (tpd-capitals-liu-tqa-false) | 960 | 70.6 | 79.0 | 78.6 | 85.3 | 73.7 | 81.4 | 76.5 |
| Logistic regression, CI top 10 (tpd-capitals-liu-tqa-false) | 10 | 64.5 | 73.3 | 76.7 | 87.5 | 69.3 | 78.8 | 76.1 |
| Logistic regression, CI random 10 (tpd-capitals-liu-tqa-false) | 10 | 58.5 | 62.4 | 53.3 | 53.8 | 56.5 | 59.0 | 55.1 |
| Logistic regression, CI top 40 (tpd-capitals-liu-tqa-false) | 40 | 67.6 | 74.2 | 80.3 | 85.0 | 72.5 | 78.4 | 75.0 |
| Logistic regression, CI random 40 (tpd-capitals-liu-tqa-false) | 40 | 64.2 | 70.0 | 63.4 | 66.6 | 63.9 | 68.7 | 64.3 |
| Logistic regression, CI top 80 (tpd-capitals-liu-tqa-false) | 80 | 67.9 | 75.3 | 80.3 | 85.1 | 72.7 | 79.1 | 75.3 |
| Logistic regression, CI random 80 (tpd-capitals-liu-tqa-false) | 80 | 65.0 | 71.0 | 67.1 | 72.9 | 65.8 | 71.8 | 67.2 |
| Logistic regression, CI top 160 (tpd-capitals-liu-tqa-false) | 160 | 68.8 | 78.8 | 79.7 | 87.3 | 73.0 | 82.1 | 77.3 |
| Logistic regression, CI random 160 (tpd-capitals-liu-tqa-false) | 160 | 67.0 | 73.4 | 70.4 | 75.2 | 68.3 | 74.1 | 68.7 |
| Logistic regression, CI top 8 per layer (tpd-capitals-liu-tqa-false) | 80 | 68.2 | 76.2 | 80.0 | 83.9 | 72.8 | 79.2 | 74.9 |
| Logistic regression, CI PCA 10 (tpd-capitals-liu-tqa-false) | 10 | 67.6 | 72.6 | 72.6 | 86.5 | 69.5 | 78.0 | 74.6 |
| Logistic regression, CI PCA 50 (tpd-capitals-liu-tqa-false) | 50 | 67.0 | 73.7 | 76.2 | 84.6 | 70.6 | 77.9 | 71.5 |
| Logistic regression, CI (tpd-capitals-both) | 960 | 66.4 | 76.0 | 73.1 | 87.4 | 69.0 | 80.4 | 76.7 |
| Logistic regression, CI top 10 (tpd-capitals-both) | 10 | 67.3 | 73.2 | 79.9 | 87.7 | 72.2 | 78.8 | 78.3 |
| Logistic regression, CI random 10 (tpd-capitals-both) | 10 | 60.8 | 64.8 | 69.8 | 76.5 | 64.3 | 69.3 | 66.0 |
| Logistic regression, CI top 40 (tpd-capitals-both) | 40 | 65.8 | 71.8 | 76.2 | 87.1 | 69.8 | 77.7 | 76.5 |
| Logistic regression, CI random 40 (tpd-capitals-both) | 40 | 65.7 | 72.3 | 73.1 | 80.5 | 68.6 | 75.5 | 74.8 |
| Logistic regression, CI top 80 (tpd-capitals-both) | 80 | 67.0 | 73.3 | 74.7 | 85.3 | 70.0 | 78.0 | 75.3 |
| Logistic regression, CI random 80 (tpd-capitals-both) | 80 | 68.2 | 75.4 | 76.7 | 85.3 | 71.5 | 79.3 | 77.5 |
| Logistic regression, CI top 160 (tpd-capitals-both) | 160 | 67.3 | 73.3 | 73.7 | 87.0 | 69.8 | 78.6 | 75.0 |
| Logistic regression, CI random 160 (tpd-capitals-both) | 160 | 67.6 | 75.5 | 73.0 | 85.5 | 69.7 | 79.4 | 76.4 |
| Logistic regression, CI top 8 per layer (tpd-capitals-both) | 80 | 67.6 | 72.7 | 72.5 | 87.9 | 69.5 | 78.6 | 74.2 |
| Logistic regression, CI PCA 10 (tpd-capitals-both) | 10 | 67.0 | 74.6 | 76.6 | 90.5 | 70.7 | 80.7 | 77.6 |
| Logistic regression, CI PCA 50 (tpd-capitals-both) | 50 | 63.6 | 71.4 | 73.9 | 90.8 | 67.6 | 79.0 | 76.2 |
| Logistic regression, CI (tpd-liu-both) | 960 | 54.5 | 53.7 | 74.3 | 84.1 | 62.2 | 65.5 | 62.8 |
| Logistic regression, CI top 10 (tpd-liu-both) | 10 | 58.5 | 56.6 | 49.8 | 56.5 | 55.1 | 56.6 | 55.5 |
| Logistic regression, CI random 10 (tpd-liu-both) | 10 | 51.0 | 51.1 | 49.6 | 50.4 | 50.5 | 50.8 | 50.2 |
| Logistic regression, CI top 40 (tpd-liu-both) | 40 | 58.5 | 63.2 | 75.0 | 84.4 | 64.9 | 71.4 | 67.6 |
| Logistic regression, CI random 40 (tpd-liu-both) | 40 | 50.4 | 50.9 | 54.2 | 62.5 | 51.9 | 55.4 | 51.7 |
| Logistic regression, CI top 80 (tpd-liu-both) | 80 | 58.2 | 63.8 | 72.4 | 85.3 | 63.7 | 72.2 | 69.2 |
| Logistic regression, CI random 80 (tpd-liu-both) | 80 | 51.2 | 52.3 | 55.6 | 64.0 | 52.9 | 56.8 | 53.4 |
| Logistic regression, CI top 160 (tpd-liu-both) | 160 | 55.2 | 58.9 | 73.9 | 82.6 | 62.4 | 68.1 | 66.2 |
| Logistic regression, CI random 160 (tpd-liu-both) | 160 | 54.7 | 57.0 | 67.1 | 82.4 | 59.5 | 66.9 | 61.2 |
| Logistic regression, CI top 8 per layer (tpd-liu-both) | 80 | 54.8 | 60.9 | 71.0 | 82.9 | 61.1 | 69.5 | 61.2 |
| Logistic regression, CI PCA 10 (tpd-liu-both) | 10 | 54.2 | 55.1 | 59.5 | 75.3 | 56.3 | 63.0 | 56.7 |
| Logistic regression, CI PCA 50 (tpd-liu-both) | 50 | 58.8 | 60.9 | 67.3 | 81.8 | 62.1 | 69.1 | 63.8 |

Means over held-out domains (leave-one-domain-out). In-domain statements are the target data of the liu and capitals-liu-tqa runs; out-of-domain ones were seen by no run. The concatenated AUC pools the held-out scores of all 18 domains into one ranking.

- in domain (11): animals, capitals, companies, counterfact, elements, facts, hotpot_qa_re, inventions, nq_re, sciq, triva_qa_re
- out of domain (7): got_larger_than, got_likely, got_neg_cities, got_neg_sp_en_trans, got_smaller_than, got_sp_en_trans, truthfulqa
- pooled (18): animals, capitals, companies, counterfact, elements, facts, got_larger_than, got_likely, got_neg_cities, got_neg_sp_en_trans, got_smaller_than, got_sp_en_trans, hotpot_qa_re, inventions, nq_re, sciq, triva_qa_re, truthfulqa
