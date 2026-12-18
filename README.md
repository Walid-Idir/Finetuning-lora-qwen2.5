# Fine-Tuning SFT avec LoRA — Classification de tâches (`Qwen/Qwen2.5-1.5B-Instruct`)

Ce dépôt présente l'adaptation du modèle **`Qwen/Qwen2.5-1.5B-Instruct`** à une tâche de classification de tâches en texte libre par **fine-tuning supervisé (SFT) avec LoRA** (bibliothèques Hugging Face `transformers`, `peft`, `trl`, `datasets`, `accelerate`).

À partir d'une description de tâche, le modèle génère **uniquement** un objet JSON valide contenant trois champs :

```json
{"categorie": "developpement", "priorite": "moyenne", "bloquant": false}
```

- **`categorie`** : `developpement`, `bug`, `reunion`, `redaction`, `analyse_donnees`, `administratif`, `support_client`, `autre`
- **`priorite`** : `haute`, `moyenne`, `basse`
- **`bloquant`** : `true` ou `false`

> **Notes :**
> - Le dataset utilise la clé **`categorie`** (en français) et le fichier de validation **`val.jsonl`**.
> - Le notebook principal détecte automatiquement `validation.jsonl` s'il est présent, et bascule sur `val.jsonl` sinon.

---

## Structure du dépôt

| Fichier | Description |
|---|---|
| `Fine_Tuning_LoRA_Qwen .ipynb` | Notebook principal exécuté (évaluation de base, fine-tuning SFT + LoRA, graphiques, sauvegarde/rechargement, fusion et vérification finale). |
| `train.jsonl` | Jeu d'entraînement (**24 exemples** au format `messages` : `system`, `user`, `assistant`). |
| `val.jsonl` | Jeu de validation (**7 exemples**) utilisé pour évaluer le modèle avant et après fine-tuning. |

---

## Étapes réalisées

1. **Étape 1 — Évaluation du modèle de base (`Qwen/Qwen2.5-1.5B-Instruct`)**  
   Inférence déterministe (`do_sample=False`) sur `val.jsonl` avec parsing JSON strict (sans balises Markdown ni texte autour) pour obtenir la référence (*baseline*).
2. **Étape 2 — Fine-tuning SFT avec LoRA**
   - Conversion des données au format `prompt` (`system` + `user`) / `completion` (`assistant`) afin de calculer la *loss* uniquement sur la réponse JSON.
   - Configuration LoRA : `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"` (**18 464 768** paramètres entraînables sur **1 562 179 072**, soit **1,18 %**).
   - Entraînement : `5` epochs, batch effectif `8` (`2 × 4`), `learning_rate=2e-4`, scheduler cosinus, `warmup_steps=2`, sélection automatique du meilleur checkpoint selon `eval_loss` (obtenu à l'**epoch 3** : `eval_loss = 0.0461`, perplexité ≈ `1.05`, durée ≈ `71 s` sur **Tesla T4** en `float16`).
   - Sauvegarde de l'adaptateur LoRA dans `./adaptateur_lora` (**85,35 Mo**), libération mémoire, puis rechargement via `PeftModel.from_pretrained`.
   - Évaluation comparative **Base vs LoRA** avec les mêmes critères, visualisation graphique et tests côte à côte hors dataset (`model.disable_adapter()`).
   - Fusion de l'adaptateur dans le modèle de base via `merge_and_unload()`, sauvegarde dans `./modele_fusionne` (**3,099 Go**), puis rechargement **sans PEFT** et vérification finale.

---

## Résultats sur `val.jsonl` (7 exemples, parsing JSON strict)

| Métrique | Base | LoRA | Fusionné (sans PEFT) | Gain |
|---|---:|---:|---:|---:|
| JSON valide (strict) | 28,6 % (2/7) | **100,0 %** (7/7) | **100,0 %** (7/7) | +71,4 % |
| Catégorie | 14,3 % (1/7) | **85,7 %** (6/7) | **85,7 %** (6/7) | +71,4 % |
| Priorité | 28,6 % (2/7) | **71,4 %** (5/7) | **71,4 %** (5/7) | +42,9 % |
| Bloquant | 14,3 % (1/7) | **71,4 %** (5/7) | **71,4 %** (5/7) | +57,1 % |
| Correspondance exacte (3/3) | 0,0 % (0/7) | **57,1 %** (4/7) | **57,1 %** (4/7) | +57,1 % |

### Exemple avant / après

**Tâche :** `Ajouter la pagination sur la liste des commandes`

- **Avant (modèle de base)** :
  ````text
  ```json
  {
    "categorie": "administratif",
    "priorite": "basse",
    "bloquant": false,
    "description": "Ajouter la pagination sur la liste des commandes"
  }
  ```
  ````
- **Après (LoRA / Fusionné)** :
  ```json
  {"categorie": "developpement", "priorite": "moyenne", "bloquant": false}
  ```

---

## Exécution (Google Colab recommandé)

Un GPU est recommandé (ex. **Google Colab T4 / L4**). Le notebook sélectionne automatiquement `bfloat16` sur GPU compatible nativement (Ampere+, compute capability ≥ 8.0) et `float16` sur Tesla T4.

1. Ouvrir `Fine_Tuning_LoRA_Qwen .ipynb` dans [Google Colab](https://colab.research.google.com).
2. Activer le GPU : **Exécution → Modifier le type d'exécution → GPU T4** (ou **L4**).
3. Importer `train.jsonl` et `val.jsonl` dans le panneau **Fichiers** à gauche.
4. Cliquer sur **Exécution → Tout exécuter**.

### Dépendances principales

```bash
pip install -U transformers peft trl datasets accelerate matplotlib
```

---

## Limites et pistes d'amélioration

- Le dataset reste très petit (24 exemples d'entraînement, 7 de validation), et `val.jsonl` sert également à sélectionner le meilleur checkpoint (`load_best_model_at_end=True`).
- En conditions réelles : augmenter la taille du dataset (quelques centaines d'exemples variés), ajouter un troisième jeu `test.jsonl` indépendant et éventuellement utiliser du décodage contraint pour garantir le schéma JSON en production.
