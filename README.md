# Deep learning — travaux pratiques

**Auteur :** Ayeb Farah

Cinq notebooks de travaux pratiques, du perceptron mono-couche jusqu’à la classification de sentiments sur IMDB. Les chiffres et les figures ci-dessous sont extraits des sorties déjà exécutées dans les notebooks. Les images sont dans `figures/`.

## Contenu

| Notebook | Sujet |
|---|---|
| `notebooks/01_perceptron_monocouche.ipynb` | Perceptron, séparabilité linéaire et variance des classes |
| `notebooks/02_fcnn_classification.ipynb` | TP 2 — réseaux entièrement connectés, binaire puis 4 classes |
| `notebooks/03_cnn_mnist.ipynb` | TP 3 — trois CNN sur MNIST |
| `notebooks/04_rnn_sentiment_imdb.ipynb` | TP 4 — Dense, CNN 1D et LSTM sur IMDB (GloVe) |
| `notebooks/05_rnn_embeddings_comparison.ipynb` | Compte rendu TP 4 — GRU, Word2Vec, FastText, TF-IDF |

Les notebooks IMDB lisent des fichiers qui ne sont pas dans ce dépôt : `IMDB Dataset.csv` (50 000 critiques) et `glove.6B.100d.txt`. Les chemins dans les notebooks pointent vers Google Drive (`/content/drive/MyDrive/TP4_DL/`) ou vers un dossier local `IMDB Dataset\`.

Pile utilisée : NumPy, pandas, Matplotlib, Seaborn, scikit-learn, TensorFlow / Keras. Le compte rendu affiche TensorFlow **2.21.0**. Le TP 4 utilise aussi NLTK et, pour Word2Vec / FastText, Gensim.

## 1. Perceptron mono-couche

Deux gaussiennes en 2D (250 points, 200 en entraînement, 50 en test). Le perceptron est entraîné 10 époques avec un pas de 0.01.

Avec une faible variance (σ² = 0.25), les classes sont séparables. Les erreurs d’entraînement tombent à zéro dès la deuxième époque : `[2, 0, 0, 0, 0, 0, 0, 0, 0, 0]`. Accuracy de test : **1.0**.

![Frontière, σ² = 0.25](figures/01_perceptron_boundary_sigma_025.png)

Avec σ² = 0.75 les nuages se recouvrent. Les erreurs d’entraînement restent entre 18 et 25 (`[25, 19, 22, 22, 23, 19, 24, 20, 22, 18]`) et ne convergent pas vers 0. L’accuracy mesurée sur ce découpage de test est encore **1.0** : le test est plus facile que l’entraînement.

![Frontière, σ² = 0.75](figures/01_perceptron_boundary_sigma_075.png)

Trente répétitions pour chaque variance :

| σ² | Erreur moyenne | Accuracy moyenne |
|---:|---:|---:|
| 0.01 | 0.000 | 1.000 |
| 0.10 | 0.001 | 0.999 |
| 0.50 | 0.133 | 0.867 |
| 0.70 | 0.201 | 0.799 |

![Erreur moyenne selon σ²](figures/01_perceptron_mean_error.png)

La frontière n’est pas unique : changer l’initialisation des poids change la droite trouvée.

## 2. Réseaux entièrement connectés (TP 2)

### Cercles concentriques (binaire)

`make_circles`, 1 000 points, 2 features, split 800 / 200 (`test_size=0.2`, `random_state=42`). Une droite ne peut pas séparer les deux anneaux.

![Dataset make_circles](figures/02_circles_dataset.png)

Modèle de départ : Dense(100, sigmoid) + Dense(1, sigmoid), **401** paramètres, entropie croisée binaire, SGD (`learning_rate=0.5`), 100 époques.

| | Loss | Accuracy |
|---|---:|---:|
| Train (époque 100) | 0.7095 | 0.4863 |
| Test | 0.7043 | **0.5000** |

La frontière reste uniforme : le réseau à sigmoïde dans la couche cachée n’apprend pas la séparation. Le notebook attribue cet échec au vanishing gradient.

![Frontière du modèle sigmoïde](figures/02_sigmoid_boundary.png)

Modèle corrigé : trois couches ReLU (64, 64, 32) puis une sortie sigmoïde, optimiseur Adam, 100 époques.

| | Loss | Accuracy |
|---|---:|---:|
| Train | 0.0005 | 1.0000 |
| Test | 0.0041 | **1.0000** |

![Frontière du modèle ReLU + Adam](figures/02_improved_boundary.png)

### Quatre blobs (multi-classes)

`make_blobs`, 4 classes, mêmes tailles de split. Les amas sont séparables linéairement. Modèle : Dense(64, ReLU) + Dense(32, ReLU) + Dense(4, softmax), **2 404** paramètres, Adam, données standardisées, labels en one-hot, 100 époques.

À l’époque 100 : train accuracy **0.9937** (loss 0.0160), validation accuracy **1.0000** (loss 0.0038). Sur le test : accuracy **1.0000**, loss **0.0038**.

Précision, rappel et F1 valent 1.00 sur les quatre classes (supports 49, 41, 53, 57). Matrice de confusion diagonale :

```
[[49,  0,  0,  0],
 [ 0, 41,  0,  0],
 [ 0,  0, 53,  0],
 [ 0,  0,  0, 57]]
```

![Matrice de confusion et courbes](figures/02_multiclass_metrics.png)

![Frontière multi-classes (entraînement)](figures/02_multiclass_boundary.png)

Accuracy selon le nombre d’échantillons (le problème reste facile à toutes les tailles) :

| Taille | Acc. train | Acc. test |
|---:|---:|---:|
| 100 | 1.0000 | 1.0000 |
| 200 | 1.0000 | 1.0000 |
| 500 | 1.0000 | 1.0000 |
| 1 000 | 0.9987 | 1.0000 |
| 1 500 | 0.9975 | 1.0000 |
| 2 000 | 0.9975 | 1.0000 |
| 3 000 | 0.9996 | 0.9967 |
| 5 000 | 0.9995 | 0.9970 |

Moyenne train 0.9991, moyenne test 0.9992. Le minimum de test est 0.9967 (3 000 échantillons).

![Accuracy selon la taille du dataset](figures/02_sample_size.png)

## 3. CNN sur MNIST (TP 3)

60 000 images d’entraînement, 10 000 de test, format `(28, 28, 1)`. Dix époques, entropie croisée catégorielle, Adam. Le score affiché est celui du test.

![Exemples MNIST](figures/03_mnist_samples.png)

| Modèle | Architecture | Paramètres | Accuracy test | Taux d’erreur |
|---|---|---:|---:|---:|
| Small | Conv 64 (3×3) → Conv 32 (3×3) → Flatten → Dense 10 | 203 434 | **98.61 %** | 1.39 % |
| Medium | Conv 32 (5×5) → MaxPool → Dropout 0.2 → Dense 128 → Dense 10 | 592 074 | **98.84 %** | 1.16 % |
| Large | Conv 30 (5×5) → MaxPool → Conv 15 (3×3) → Dropout 0.2 → Dense 128 → Dense 50 → Dense 10 | 203 933 | **98.96 %** | 1.04 % |

Validation à l’époque 10 : Small 0.9861, Medium 0.9884, Large 0.9896. Le Large CNN est le plus précis, avec à peu près autant de paramètres que le Small.

## 4. Sentiment IMDB — Dense, CNN, LSTM (TP 4)

50 000 critiques, 25 000 positives et 25 000 négatives, aucune valeur manquante. Split 40 000 / 10 000. Nettoyage HTML, ponctuation et mots d’une lettre. Tokenizer limité aux 5 000 mots les plus fréquents (taille de vocabulaire constatée : 92 547), padding à 100 tokens. Embeddings GloVe 100d (400 000 vecteurs) gelés. Six époques.

| Modèle | Test loss | Test accuracy | Val. accuracy (époque 6) |
|---|---:|---:|---:|
| Dense (Embedding → Flatten → sigmoïde) | 0.5391 | **0.7430** | 0.7414 |
| CNN 1D (128 filtres, kernel 5, GlobalMaxPool) | 0.3354 | **0.8490** | 0.8484 |
| LSTM (128 unités) | 0.3455 | **0.8456** | 0.8479 |

![Accuracy de test](figures/04_accuracy_bars.png)

Le réseau dense plafonne vers 74 % en validation pendant que le train continue de monter : la loss de validation remonte après l’époque 2 (0.5230 → 0.5371).

![Courbes du réseau dense](figures/04_dense_curves.png)

Le CNN atteint 0.849 sur le test. L’accuracy de validation se stabilise vers 0.85 alors que le train dépasse 0.92.

![Courbes du CNN](figures/04_cnn_curves.png)

Le LSTM suit la validation de près (val. accuracy 0.8479, test 0.8456) et termine avec une loss de test proche de celle du CNN (0.3455 contre 0.3354).

![Courbes du LSTM](figures/04_lstm_curves.png)

Sur une critique tirée au hasard (instance 6618, label négatif), les trois modèles prédisent négatif : Dense 0.033, CNN 0.014, LSTM 0.001.

## 5. Compte rendu — embeddings et architectures

Même protocole IMDB (GloVe gelé, 6 époques, maxlen 100), ré-entraîné, puis GRU, CNN+RNN, Word2Vec, FastText et TF-IDF. Les scores GloVe de cette passe diffèrent légèrement de ceux du notebook 04.

Accuracy de test :

| Modèle | GloVe | Word2Vec | FastText | TF-IDF |
|---|---:|---:|---:|---:|
| LSTM | 0.8505 | 0.8596 | 0.8486 | 0.9005 |
| GRU | **0.8590** | **0.8738** | **0.8626** | 0.9005 |
| RNN+CNN | 0.8454 | 0.8458 | 0.8388 | 0.9005 |

La colonne TF-IDF est une régression logistique sur TF-IDF, répétée sur les trois lignes : **0.9005**. C’est le meilleur score du tableau. Parmi les réseaux, le GRU avec Word2Vec est devant (0.8738).

Repères de la passe GloVe seule : Dense 0.7398, CNN 0.8117, LSTM 0.8505, GRU 0.8590, RNN+CNN 0.8454.

Sept critiques du test sont annotées dans le notebook ; les polarités prédites y coïncident avec les labels (exemples : positive à 0.973, négative à 0.478 et 0.489, positive à 0.979).
