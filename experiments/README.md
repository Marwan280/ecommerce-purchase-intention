# Experiments and bonus verification

Keep concise, reviewable records here. Store bulky intermediate outputs in the ignored `local/` folder. For each run record the dataset checksum, cleaning revision, split manifest, config path, experiment seed, source revision, environment, feature set, fit scope, method and evidence links. Capture class balance, threshold choice, metrics and error analysis for classification. Capture the evaluated values of k, inertia, silhouette and profiles for clustering.

## Assistant examples to verify

Use an evidence record with a short reviewed summary, version or run ID, and a path or section reference to the result. Test natural-language variations and include an unsupported question that produces an insufficient-evidence response.

| Proposed question | Evidence to verify | Answer and exact reference |
| --- | --- | --- |
| How do purchase rates differ by visitor type? | EDA table with counts and conversion denominators | Pending |
| Which classifier has the strongest validation average precision? | Three-model comparison on the shared validation split | Pending |
| Which browsing segment has the highest observed purchase rate? | Versioned segment profiles with sizes and rates | Pending |

## What-if scenarios to verify

Choose plausible, in-range records with Member 3. Record complete original and modified inputs, pipeline version, both probabilities, signed percentage-point change, and interpretation. Also check that identical inputs give zero change and invalid inputs fail validation.

| Proposed change | Original → modified probability and change | Interpretation |
| --- | --- | --- |
| Increase product page count and time together | Pending | Pending |
| Change visitor type using another supported category | Pending | Pending |
| Compare weekday and weekend inputs | Pending | Pending |

Interpret the change as a response of the fitted model. The scenarios provide no causal evidence.
