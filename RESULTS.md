[Project](README.md)

# Model card and measured results

**Intended use.** Demonstrate a review queue on synthetic releases. The label represents a simulated post-release problem. The data generator defines its own distribution, so these metrics cannot predict actual incident rates.

**Inputs.** Changed file count, recent failure count, percentage of uncovered code and a configuration change flag. All are available before rollout. Exclude post-deployment alerts from training features.

## Reproduction

Python 3.12, scikit-learn 1.8.0, seed 42. The 3,000 rows split into 1,800 training, 600 validation and 600 test examples in generation order. The generator is independent across rows. This mimics the mechanics of a time split without claiming actual temporal behavior.

| Test metric | Recent-failure rule | Logistic regression |
| --- | ---: | ---: |
| Missed risky releases | 32 | 18 |
| Unnecessary reviews | 206 | 250 |
| Correct reviews | 95 | 109 |
| Correct passes | 267 | 223 |
| Recall | 74.8% | 85.8% |
| Precision | 31.6% | 30.4% |
| Cost in assumed units | 366 | 340 |

The rule flags a release with at least one recent failure. The model uses the threshold **0.10** selected on validation. A miss costs five units and an unnecessary review costs one. The candidate catches 14 additional problems at the cost of 44 extra false alarms. Under this assumption it saves 26 units, while adding 58 reviews in total.

**Where the decision changes.** Holding these predictions fixed, the break-even cost of a miss is 44 / 14, or about 3.14 unnecessary reviews. A team with little review capacity might prefer the baseline. Revisit the threshold on validation data if costs change.

## Quality and monitoring limits

The promotion rule requires recall of at least 0.60 and strictly lower test cost than the baseline. The lab compares a single pair of policies. Repeated selection on the same holdout would leak test information. Use a new future window for subsequent production decisions.

Seed 100 with 500 examples produced no flagged means in the reference batch. Increasing changed file counts triggered a shift of 6.551 training standard deviations. This simple statistic misses variance-only and joint shifts. Investigate the source and wait for ground truth before deciding whether to retrain.
