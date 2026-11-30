# REMARQUES.md — Remarques importantes du projet

> Fichier de remarques à respecter pendant tout le projet, par l'équipe comme par Claude Code.
> On ajoute une remarque dès qu'on pense à quelque chose d'important (une règle, un piège, une leçon apprise, une consigne du professeur).
>
> **Comment ajouter une remarque :** copier le modèle en bas du fichier, lui donner le numéro suivant, la date et l'auteur.
> Claude Code doit lire ce fichier avant chaque tâche et respecter toutes les remarques.

---

## R1 — Garder le code aussi simple et clair que possible ⭐

**Date :** 30/11 · **Auteur :** équipe · **Priorité :** haute

Nous sommes **débutants** et nous devons **comprendre chaque ligne de code et la présenter à notre professeur** pendant la soutenance. Un code simple qu'on sait expliquer vaut mieux qu'un code avancé qu'on ne maîtrise pas.

**À faire :**
- Écrire le code **étape par étape**, une idée par cellule de notebook ou par fonction courte.
- Utiliser des **noms de variables explicites** : `X_train`, `y_test`, `best_model`, `failure_rate` plutôt que `df2`, `tmp`, `m`.
- Ajouter un **commentaire en français** au-dessus de chaque bloc pour dire *ce qu'il fait et pourquoi*.
- Mettre une **cellule Markdown** avant chaque étape du notebook pour expliquer ce qu'on va faire, puis une après pour interpréter le résultat.
- Utiliser les fonctions standards de scikit-learn telles qu'elles sont présentées dans la documentation et les cours (`Pipeline`, `GridSearchCV`, `classification_report`, etc.).
- Afficher les résultats intermédiaires (`.shape`, `.head()`, `value_counts()`) pour pouvoir montrer ce qui se passe.
- Préférer plusieurs lignes simples à une seule ligne compliquée.

**À éviter :**
- Les compréhensions de listes imbriquées, les `lambda` complexes, les enchaînements de méthodes très longs.
- Les classes, décorateurs, héritages ou abstractions inutiles : des **fonctions simples** suffisent.
- Les bibliothèques en plus de celles listées dans `CLAUDE.md` sans en discuter avec l'équipe.
- Les « astuces » ou optimisations qu'on ne saurait pas expliquer à l'oral.
- Le code copié sans le comprendre : si une ligne n'est pas claire, on la simplifie ou on la commente.

**Test simple :** chaque membre doit pouvoir répondre à la question du professeur *« Que fait cette ligne et pourquoi ? »* pour n'importe quelle ligne de sa partie.

**Exemple :**

```python
# ❌ À éviter : trop compact, difficile à expliquer
res = {n: f1_score(y_test, m.fit(X_train, y_train).predict(X_test)) for n, m in models.items()}

# ✅ Préférer : étape par étape, facile à présenter
results = {}
for model_name, model in models.items():
    # 1. Entraîner le modèle sur les données d'entraînement
    model.fit(X_train, y_train)
    # 2. Prédire sur les données de test
    y_pred = model.predict(X_test)
    # 3. Calculer le F1-score et le sauvegarder
    results[model_name] = f1_score(y_test, y_pred)
    print(model_name, "-> F1 =", round(results[model_name], 3))
```

---

<!-- Ajouter les nouvelles remarques ci-dessous, en gardant la numérotation R2, R3, ... -->

## Modèle pour une nouvelle remarque

```markdown
## Rn — Titre court de la remarque

**Date :** JJ/MM · **Auteur :** Mx · **Priorité :** haute / moyenne / basse

Description : quoi, pourquoi.

**À faire :** ...
**À éviter :** ...
```
