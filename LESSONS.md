[Project](README.md)

# Seven exercises from a release log to a service

| Step | Do this | Explain it back |
| --- | --- | --- |
| 1. Define the task | Identify the prediction time and the label window | Why would the number of post-release pages leak the answer? |
| 2. Inspect features | Print a few synthetic rows and the positive fraction | Which values should be counts? What would a missing value mean? |
| 3. Fit | Trace the training-only scaler and logistic regression | A weighted sum plus sigmoid produces a probability. The threshold turns that estimate into a queue decision. |
| 4. Tune | Examine the six validation thresholds in the logged evaluation | Which would reduce unnecessary review work? What happens to missed releases? |
| 5. Track | Compare MLflow run parameters, dataset hashes, metrics and artifacts | A run ID identifies one experiment. A version in service is a separate decision. |
| 6. Serve | Submit one valid request and one with a negative change count | Why does input validation happen before the model runs? |
| 7. Operate | Inject drift, switch the release and then roll back | Which signal indicates changed input and which proves accuracy loss? |

## Try a policy change

Write a test for an alternative admission gate with a maximum review budget. On the seed-42 holdout the current candidate issues 359 reviews. With a limit of 320 the current release would be rejected. Choose a threshold on validation first, then measure it on a fresh holdout.

**Further reading** — [Made With ML course](https://madewithml.com/courses/mlops/) · [MLflow local database tutorial](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/)
