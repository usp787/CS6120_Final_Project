# BANKING77-OOS

From Zhang et al. (2022), [Are Pretrained Transformers Robust in Intent Classification? A Missing Ingredient in Evaluation of Out-of-Scope Intent Detection](https://aclanthology.org/2022.nlp4convai-1.2). Downloaded from [jianguoz/Few-Shot-Intent-Detection](https://github.com/jianguoz/Few-Shot-Intent-Detection/tree/fa9553312b1dba54b1be0aae2d30b13171f898e5/Datasets/BANKING77-OOS) at commit `fa95533` by `scripts/fetch_data.py`, which checks every source file against its git blob id and converts the text files (`seq.in`, `label`, `label_original`) to parquet.

BANKING77's 77 intents are split into 50 in-scope intents and 27 held-out ones. Queries from the held-out intents are in-domain out-of-scope (ID-OOS): banking questions that a system trained on the 50 intents can't answer. Out-of-domain out-of-scope (OOD-OOS) queries are general questions taken from CLINC150.

| File | In-scope | ID-OOS | OOD-OOS |
|---|---|---|---|
| `train.parquet` | 5,905 | 2,062 | – |
| `valid.parquet` | 1,506 | 530 | 200 |
| `test.parquet` | 2,000 | 1,080 | 1,000 |

Columns:

| Column | Contents |
|---|---|
| `text` | The query, lowercased as in the source |
| `label` | What a classifier trained on the 50 in-scope intents should predict: the intent, or `oos` |
| `kind` | `in_scope`, `id_oos` or `ood_oos` |
| `intent` | The BANKING77 intent name (also for ID-OOS); empty for OOD-OOS |

Things to know:

- **Train on `kind == "in_scope"` only.** The paper's training set has no out-of-scope queries; the source repo's 2,062 ID-OOS training queries are kept here but not used.
- **Same queries as BANKING77.** Compared after lowercasing and dropping punctuation, `train` and `valid` together match BANKING77's train split (9,990 of 10,003 queries) and `test` matches BANKING77's test split (3,076 of 3,080). So the test split is no more mixed with training data than BANKING77's own test split is.
- **Use a classifier trained on the 50 in-scope intents.** One trained on all 77 BANKING77 intents has seen the held-out intents, which defeats the test.
- The source repo states no license. The queries come from BANKING77 (CC-BY-4.0, Casanueva et al., 2020) and CLINC150 (CC-BY-3.0, Larson et al., 2019); cite all three papers.

The 27 held-out intents: `age_limit`, `atm_support`, `card_acceptance`, `card_delivery_estimate`, `card_not_working`, `card_swallowed`, `compromised_card`, `contactless_not_working`, `exchange_rate`, `get_disposable_virtual_card`, `get_physical_card`, `getting_virtual_card`, `lost_or_stolen_card`, `passcode_forgotten`, `pin_blocked`, `receiving_money`, `terminate_account`, `top_up_by_bank_transfer_charge`, `top_up_by_card_charge`, `top_up_by_cash_or_cheque`, `top_up_limits`, `topping_up_by_card`, `transfer_into_account`, `unable_to_verify_identity`, `verify_my_identity`, `verify_source_of_funds`, `virtual_card_not_working`.
